// Compile one SKINNY kernel source exactly as DynamisGPU's Metal bridge does (MTLMathModeSafe, precise functions,
// `#pragma METAL fp contract(off)` + `#line 1` prefix), specialize it with the given function constants as the
// one-row pipeline does, and serialize the resulting compute pipeline into a binary archive (the GPU machine code).
// usage: archive <source.metal> <entry> <out.metallib> <index=value>...
import Foundation
import Metal

let args = CommandLine.arguments
guard args.count >= 4 else { fatalError("usage: archive <source.metal> <entry> <out.metallib> <index=value>...") }
let text = try String(contentsOfFile: args[1], encoding: .utf8)
let device = MTLCreateSystemDefaultDevice()!
let options = MTLCompileOptions()
options.mathMode = .safe
options.mathFloatingPointFunctions = .precise
let library = try device.makeLibrary(source: "#pragma METAL fp contract(off)\n#line 1\n" + text, options: options)
let values = MTLFunctionConstantValues()
for kv in args.dropFirst(4) {
    let p = kv.split(separator: "=")
    var v = UInt32(p[1])!
    values.setConstantValue(&v, type: .uint, index: Int(p[0])!)
}
let function = try library.makeFunction(name: args[2], constantValues: values)
let descriptor = MTLComputePipelineDescriptor()
descriptor.computeFunction = function
let archive = try device.makeBinaryArchive(descriptor: MTLBinaryArchiveDescriptor())
try archive.addComputePipelineFunctions(descriptor: descriptor)
try archive.serialize(to: URL(fileURLWithPath: args[3]))
print("\(args[2]) \(args.dropFirst(4).joined(separator: " ")) -> \(args[3]) on \(device.name)")
