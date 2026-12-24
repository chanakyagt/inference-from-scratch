#include "common.h"

__global__ void add_elements(const float *a, const float *b, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

EXPORT int vector_add(const float *a, const float *b, float *out, int n) {
    const int threads = 256;
    size_t bytes = n * sizeof(float);
    float *device = nullptr;
    cudaError_t error = cudaMalloc(&device, 3 * bytes);
    if (error != cudaSuccess) return error;
    cudaMemcpy(device, a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device + n, b, bytes, cudaMemcpyHostToDevice);
    add_elements<<<(n + threads - 1) / threads, threads>>>(device, device + n, device + 2 * n, n);
    error = cudaMemcpy(out, device + 2 * n, bytes, cudaMemcpyDeviceToHost);
    cudaFree(device);
    return error;
}
