// Reference Apple Metal solution (Objective-C++), answer key.
//
// EXPERIMENTAL / untested on hardware. Demonstrates how a Metal solution plugs
// into the harness: A, B, C arrive as host pointers; solve() stages them into
// MTLBuffers, runs a Metal Shading Language kernel, and copies the result back
// into C. Build/run on macOS: `leetgpu run 01_vector_addition -s reference.mm -b metal`.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstddef>
#include <cstring>

static const char* kKernelSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void vadd(device const float* A [[buffer(0)]],
                 device const float* B [[buffer(1)]],
                 device float*       C [[buffer(2)]],
                 constant uint&      N [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < N) C[i] = A[i] + B[i];
}
)";

extern "C" void solve(const float* A, const float* B, float* C, size_t N) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        NSError* err = nil;
        id<MTLLibrary> lib =
            [dev newLibraryWithSource:[NSString stringWithUTF8String:kKernelSrc]
                              options:nil
                                error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"vadd"];
        id<MTLComputePipelineState> pso =
            [dev newComputePipelineStateWithFunction:fn error:&err];

        size_t bytes = N * sizeof(float);
        id<MTLBuffer> bA = [dev newBufferWithBytes:A length:bytes
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithBytes:B length:bytes
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:bytes
                                            options:MTLResourceStorageModeShared];
        uint n32 = (uint)N;
        id<MTLBuffer> bN = [dev newBufferWithBytes:&n32 length:sizeof(uint)
                                           options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bC offset:0 atIndex:2];
        [enc setBuffer:bN offset:0 atIndex:3];

        NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;
        if (tg > N) tg = N ? N : 1;
        [enc dispatchThreads:MTLSizeMake(N, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        memcpy(C, bC.contents, bytes);
    }
}
