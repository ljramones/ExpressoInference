// metal_count.dylib: count Metal compute work issued by any process it is injected into
// (DYLD_INSERT_LIBRARIES). At load it finds the concrete classes Metal returns on this machine for a
// command buffer and for compute command encoders (serial and concurrent dispatch types, and one
// made from a compute pass descriptor), and replaces these methods with counting wrappers that then
// call the original implementation:
//   dispatchThreadgroups:threadsPerThreadgroup:, dispatchThreads:threadsPerThreadgroup:,
//   dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:  -> dispatches
//   memoryBarrierWithScope:, memoryBarrierWithResources:count:                            -> barriers
//   endEncoding (compute encoders)                                                       -> encoders
//   commit (command buffers)                                                             -> commits
// At exit (and on SIGUSR1) it appends one JSON line to $METAL_COUNT_OUT (or stderr):
//   {"pid":..,"argv0":..,"dispatches":..,"barriers":..,"encoders":..,"commits":..}
// Per decode token = difference between two runs that decode different token counts.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <stdatomic.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static _Atomic long n_dispatch = 0, n_barrier = 0, n_encoder = 0, n_commit = 0;

#define MAX_HOOKS 64
static Method hook_method[MAX_HOOKS];
static IMP hook_orig[MAX_HOOKS];
static int n_hooks = 0;

static IMP original(id self, SEL cmd) {
    Method m = class_getInstanceMethod(object_getClass(self), cmd);
    for (int i = 0; i < n_hooks; i++) {
        if (hook_method[i] == m) return hook_orig[i];
    }
    abort();
}

static void w_dispatch_tg(id self, SEL cmd, MTLSize a, MTLSize b) {
    atomic_fetch_add(&n_dispatch, 1);
    ((void (*)(id, SEL, MTLSize, MTLSize))original(self, cmd))(self, cmd, a, b);
}
static void w_dispatch_indirect(id self, SEL cmd, id buf, NSUInteger off, MTLSize b) {
    atomic_fetch_add(&n_dispatch, 1);
    ((void (*)(id, SEL, id, NSUInteger, MTLSize))original(self, cmd))(self, cmd, buf, off, b);
}
static void w_barrier_scope(id self, SEL cmd, MTLBarrierScope scope) {
    atomic_fetch_add(&n_barrier, 1);
    ((void (*)(id, SEL, MTLBarrierScope))original(self, cmd))(self, cmd, scope);
}
static void w_barrier_resources(id self, SEL cmd, const id *res, NSUInteger count) {
    atomic_fetch_add(&n_barrier, 1);
    ((void (*)(id, SEL, const id *, NSUInteger))original(self, cmd))(self, cmd, res, count);
}
static void w_end_encoding(id self, SEL cmd) {
    atomic_fetch_add(&n_encoder, 1);
    ((void (*)(id, SEL))original(self, cmd))(self, cmd);
}
static void w_commit(id self, SEL cmd) {
    atomic_fetch_add(&n_commit, 1);
    ((void (*)(id, SEL))original(self, cmd))(self, cmd);
}

static void hook(Class cls, SEL sel, IMP replacement) {
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    for (int i = 0; i < n_hooks; i++) {
        if (hook_method[i] == m) return;  // shared by an already hooked class
    }
    if (n_hooks == MAX_HOOKS) return;
    hook_method[n_hooks] = m;
    hook_orig[n_hooks] = method_getImplementation(m);
    n_hooks++;
    method_setImplementation(m, replacement);
}

static void hook_encoder(Class cls) {
    hook(cls, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)w_dispatch_tg);
    hook(cls, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)w_dispatch_tg);
    hook(cls, @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:), (IMP)w_dispatch_indirect);
    hook(cls, @selector(memoryBarrierWithScope:), (IMP)w_barrier_scope);
    hook(cls, @selector(memoryBarrierWithResources:count:), (IMP)w_barrier_resources);
    hook(cls, @selector(endEncoding), (IMP)w_end_encoding);
}

static void report(void) {
    const char *path = getenv("METAL_COUNT_OUT");
    FILE *f = path ? fopen(path, "a") : stderr;
    if (!f) f = stderr;
    const char *argv0 = getprogname();
    fprintf(f, "{\"pid\": %d, \"argv0\": \"%s\", \"hooks\": %d, \"dispatches\": %ld, \"barriers\": %ld, \"encoders\": %ld, \"commits\": %ld}\n",
            getpid(), argv0 ? argv0 : "?", n_hooks, atomic_load(&n_dispatch), atomic_load(&n_barrier),
            atomic_load(&n_encoder), atomic_load(&n_commit));
    if (f != stderr) fclose(f);
}

static void on_signal(int sig) {
    (void)sig;
    report();
}

__attribute__((constructor)) static void metal_count_init(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSMutableSet *buffers = [NSMutableSet set], *encoders = [NSMutableSet set];
        id<MTLCommandBuffer> cbs[3] = {[q commandBuffer], [q commandBufferWithUnretainedReferences], nil};
        MTLCommandBufferDescriptor *d = [MTLCommandBufferDescriptor new];
        cbs[2] = [q commandBufferWithDescriptor:d];
        for (int i = 0; i < 3; i++) {
            id<MTLCommandBuffer> cb = cbs[i];
            [buffers addObject:object_getClass(cb)];
            id<MTLComputeCommandEncoder> e1 = [cb computeCommandEncoder];
            [encoders addObject:object_getClass(e1)];
            [e1 endEncoding];
            id<MTLComputeCommandEncoder> e2 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [encoders addObject:object_getClass(e2)];
            [e2 endEncoding];
            MTLComputePassDescriptor *pd = [MTLComputePassDescriptor computePassDescriptor];
            pd.dispatchType = MTLDispatchTypeConcurrent;
            id<MTLComputeCommandEncoder> e3 = [cb computeCommandEncoderWithDescriptor:pd];
            [encoders addObject:object_getClass(e3)];
            [e3 endEncoding];
        }
        for (Class c in encoders) hook_encoder(c);
        for (Class c in buffers) hook(c, @selector(commit), (IMP)w_commit);
        // the probe encoders above ran before the hooks: counts start at zero
        atexit(report);
        signal(SIGUSR1, on_signal);
        if (getenv("METAL_COUNT_VERBOSE")) {
            fprintf(stderr, "metal_count: %d hooks; buffers %s; encoders %s\n", n_hooks,
                    [[[buffers allObjects] description] UTF8String], [[[encoders allObjects] description] UTF8String]);
        }
    }
}
