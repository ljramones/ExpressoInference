// Overnight step 5 (Larry, 2026-12-11): a GPU capture (.gputrace) of the SKINNY quantized GEMM pipelines, for Xcode's
// Metal debugger (registers, spills and occupancy per pipeline). Each pipeline is compiled from the generated Metal
// source with its function constants (QFORMAT 1, QBLOCK 2, QROWS 3, QTPC 4) and fast math off, then dispatched once
// (4096 x 4096, m = its rows) inside one capture. Needs MTL_CAPTURE_ENABLED=1.
//   capture_skinny OUT.gputrace LABEL:SOURCE.metal:ENTRY:ROWS:FORMAT:CPT ...
// Prints each pipeline's maxTotalThreadsPerThreadgroup and threadgroup memory.
import Foundation
import Metal

struct Params {
    var m: UInt32, n: UInt32, k: UInt32, lda: UInt32, ldb: UInt32, ldc: UInt32
    var alpha: Float, beta: Float
    var transB: UInt32, strideA: UInt32, strideB: UInt32, strideC: UInt32, transA: UInt32
    var bias: UInt32, act: UInt32, gated: UInt32, residual: UInt32, qparams: UInt32, qhigh: UInt32
}

let args = CommandLine.arguments
guard args.count >= 3 else { print("usage: capture_skinny OUT.gputrace LABEL:SOURCE:ENTRY:ROWS:FORMAT:CPT ..."); exit(2) }
let device = MTLCreateSystemDefaultDevice()!
print("device \(device.name) \(device.architecture.name)")
let n: UInt32 = 4096, k: UInt32 = 4096
var entries: [(String, MTLComputePipelineState, UInt32, UInt32)] = []
var sources: [String: MTLLibrary] = [:]
for spec in args.dropFirst(2) {
    let p = spec.split(separator: ":").map(String.init)
    guard p.count == 6 else { print("bad spec \(spec)"); exit(2) }
    let (label, path, entry) = (p[0], p[1], p[2])
    var rows = UInt32(p[3])!, format = UInt32(p[4])!, block: UInt32 = 256, tpc: UInt32 = 32
    let cpt = UInt32(p[5])!
    do {
        let lib: MTLLibrary
        if let l = sources[path] { lib = l } else {
            let opts = MTLCompileOptions()
            opts.fastMathEnabled = false
            lib = try device.makeLibrary(source: try String(contentsOfFile: path, encoding: .utf8), options: opts)
            sources[path] = lib
        }
        let values = MTLFunctionConstantValues()
        values.setConstantValue(&format, type: .uint, index: 1)
        values.setConstantValue(&block, type: .uint, index: 2)
        values.setConstantValue(&rows, type: .uint, index: 3)
        values.setConstantValue(&tpc, type: .uint, index: 4)
        let fn = try lib.makeFunction(name: entry, constantValues: values)
        let ps = try device.makeComputePipelineState(function: fn)
        print("\(label): maxTotalThreadsPerThreadgroup \(ps.maxTotalThreadsPerThreadgroup), threadExecutionWidth \(ps.threadExecutionWidth), "
              + "staticThreadgroupMemoryLength \(ps.staticThreadgroupMemoryLength)")
        entries.append((label, ps, rows, cpt))
    } catch {
        print("\(label): FAILED \(error)")
    }
}
func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModePrivate)! }
let a = buffer(16 * Int(k) * 2), weights = buffer(64 << 20), c = buffer(16 * Int(n) * 2)
let bias = buffer(16 * Int(n) * 2), gate = buffer(16 * Int(n) * 2), residual = buffer(16 * Int(n) * 2)
let queue = device.makeCommandQueue()!
let manager = MTLCaptureManager.shared()
let descriptor = MTLCaptureDescriptor()
descriptor.captureObject = device
descriptor.destination = .gpuTraceDocument
descriptor.outputURL = URL(fileURLWithPath: args[1])
do { try manager.startCapture(with: descriptor) } catch { print("capture failed to start: \(error) (MTL_CAPTURE_ENABLED=1?)"); exit(1) }
for (label, ps, rows, cpt) in entries {
    var params = Params(m: rows, n: n, k: k, lda: k, ldb: k, ldc: n, alpha: 1, beta: 0, transB: 1, strideA: 0, strideB: 0,
                        strideC: 0, transA: 0, bias: 0, act: 0, gated: 0, residual: 0, qparams: n * k / 8, qhigh: 0)
    let cb = queue.makeCommandBuffer()!
    cb.label = label
    let e = cb.makeComputeCommandEncoder()!
    e.label = label
    e.setComputePipelineState(ps)
    e.setBuffer(a, offset: 0, index: 0); e.setBuffer(weights, offset: 0, index: 1); e.setBuffer(c, offset: 0, index: 2)
    e.setBuffer(bias, offset: 0, index: 3); e.setBuffer(gate, offset: 0, index: 4); e.setBuffer(residual, offset: 0, index: 5)
    e.setBytes(&params, length: MemoryLayout<Params>.stride, index: 6)
    let columns = Int(256 / 32 * cpt)
    e.dispatchThreadgroups(MTLSize(width: (Int(n) + columns - 1) / columns, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}
manager.stopCapture()
print("captured \(entries.count) pipelines to \(args[1])")
