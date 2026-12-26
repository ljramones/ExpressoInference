// metal-flash-attention feasibility (Phase 2a W3 follow-up; Larry's overnight commission step 8, 2026-12-11).
// MFA (this clone) has no causal mask and no GQA: its forward kernel is generated for one head, non-causal, D = 128, FP16
// Q/K/V, FP32 O and L. In the 512 x 32K cell the rows are the last 512 positions, so a causal mask would trim only the
// final 512 keys (about 1.5% of the work): a non-causal kernel there is a fair speed probe for C2.5's cell.
//   mfa-probe OUT-DIR
// Writes the generated source, the dispatch geometry, a check of 8 sampled rows against an FP64 CPU reference, and the
// steady time of 32 heads (one dispatch per head, K and V per head) back to back.
import FlashAttention
import Foundation
import Metal

let rows = 512, keys = 32768, d = 128, heads = 32
let out = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".")
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
var log = ""
func say(_ s: String) { print(s); log += s + "\n" }

var desc = AttentionDescriptor()
desc.lowPrecisionInputs = true
desc.lowPrecisionIntermediates = false
desc.matrixDimensions = (row: UInt32(rows), column: UInt32(keys), head: UInt16(d))
desc.transposeState = (Q: false, K: false, V: false, O: false)
let kernel = AttentionKernel(descriptor: desc.kernelDescriptor(type: .forward))
let source = kernel.createSource()
try source.write(to: out.appendingPathComponent("mfa_forward_d128.metal"), atomically: true, encoding: .utf8)
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(source: source, options: nil)
let constants = MTLFunctionConstantValues()
desc.setFunctionConstants(constants)
let function = try library.makeFunction(name: "attention", constantValues: constants)
let pd = MTLComputePipelineDescriptor()
pd.computeFunction = function
pd.maxTotalThreadsPerThreadgroup = 1024
let pipeline = try device.makeComputePipelineState(descriptor: pd, options: [], reflection: nil)
let blockR = Int(kernel.blockDimensions.parallelization)
say("device \(device.name); MFA forward D=\(d) FP16: threadgroup \(kernel.threadgroupSize) threads, block rows \(blockR), "
    + "threadgroup memory \(kernel.threadgroupMemoryAllocation) B (dynamic), maxTotalThreadsPerThreadgroup \(pipeline.maxTotalThreadsPerThreadgroup)")

// Data: random FP16 in [-1, 1]; K and V per head (no GQA in MFA).
var rng = SystemRandomNumberGenerator()
func halves(_ n: Int) -> [Float16] { (0..<n).map { _ in Float16(Float.random(in: -1...1, using: &rng)) } }
let q = halves(rows * d), k = halves(keys * d), v = halves(keys * d)
func buf<T>(_ a: [T]) -> MTLBuffer { a.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! } }
let bq = buf(q)
let bk = (0..<heads).map { _ in buf(k) }, bv = (0..<heads).map { _ in buf(v) }   // distinct copies: no cross-head cache reuse
let bo = (0..<heads).map { _ in device.makeBuffer(length: rows * d * 4, options: .storageModeShared)! }
let bl = (0..<heads).map { _ in device.makeBuffer(length: rows * 4, options: .storageModeShared)! }
let queue = device.makeCommandQueue()!

func encode(_ e: MTLComputeCommandEncoder, head h: Int) {
    e.setComputePipelineState(pipeline)
    e.setThreadgroupMemoryLength(Int(kernel.threadgroupMemoryAllocation), index: 0)
    e.setBuffer(bq, offset: 0, index: 0); e.setBuffer(bk[h], offset: 0, index: 1); e.setBuffer(bv[h], offset: 0, index: 2)
    e.setBuffer(bo[h], offset: 0, index: 3); e.setBuffer(bl[h], offset: 0, index: 4)
    e.dispatchThreadgroups(MTLSize(width: (rows + blockR - 1) / blockR, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: Int(kernel.threadgroupSize), height: 1, depth: 1))
}

// Correctness: head 0, 8 sampled rows against FP64 (non-causal softmax(q k^T / sqrt(d)) v).
do {
    let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    encode(e, head: 0); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let o = bo[0].contents().bindMemory(to: Float.self, capacity: rows * d)
    var worst = 0.0
    for r in stride(from: 0, to: rows, by: rows / 8) {
        var s = [Double](repeating: 0, count: keys), mx = -Double.infinity
        for j in 0..<keys {
            var dot = 0.0
            for i in 0..<d { dot += Double(q[r * d + i]) * Double(k[j * d + i]) }
            s[j] = dot / Double(d).squareRoot(); mx = max(mx, s[j])
        }
        var sum = 0.0, acc = [Double](repeating: 0, count: d)
        for j in 0..<keys { let w = exp(s[j] - mx); sum += w; for i in 0..<d { acc[i] += w * Double(v[j * d + i]) } }
        for i in 0..<d { worst = max(worst, abs(Double(o[r * d + i]) - acc[i] / sum)) }
    }
    say(String(format: "check: 8 rows of head 0 against FP64: max |diff| %.3e (%@)", worst, worst <= 3e-3 ? "pass" : "FAIL"))
}

// Timing: 32 heads per call, encoders of calls back to back for >= 0.3 s; median of 3; repeated until two consecutive
// measurements agree within 1% (at most 8).
func perCall(_ calls: Int) -> Double {
    var cbs: [MTLCommandBuffer] = []
    let t = DispatchTime.now().uptimeNanoseconds
    for _ in 0..<calls {
        let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        for h in 0..<heads { encode(e, head: h) }
        e.endEncoding(); cb.commit(); cbs.append(cb)
    }
    cbs.last!.waitUntilCompleted()
    return Double(DispatchTime.now().uptimeNanoseconds - t) / 1e3 / Double(calls)
}
let pilot = perCall(2)
let calls = max(4, Int((0.3e6 / pilot).rounded(.up)))
var runs: [Double] = []
repeat {
    var three = (0..<3).map { _ in perCall(calls) }
    three.sort()
    runs.append(three[1])
} while runs.count < 8 && (runs.count < 2 || abs(runs[runs.count - 1] / runs[runs.count - 2] - 1) > 0.01)
let us = runs.last!
let flops = 4.0 * Double(d) * Double(heads) * Double(rows) * Double(keys)   // non-causal: every row x key pair
say(String(format: "timing: 32 heads x 512 rows x 32768 keys (non-causal): %.1f us per call (%d measurements%@); %.2f TFLOPS",
           us, runs.count, runs.count == 8 ? ", unstable" : "", flops / us / 1e6))
try log.write(to: out.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8)
