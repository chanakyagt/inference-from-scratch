#include "common.h"

__global__ void matmul_naive_elements(const float *a, const float *b, float *out, int m, int k, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    float total = 0.0f;
    for (int i = 0; i < k; i++) total += a[(size_t)row * k + i] * b[(size_t)i * n + col];
    out[(size_t)row * n + col] = total;
}

EXPORT int matmul_naive(const float *a, const float *b, float *out, int m, int k, int n) {
    const int side = 16;
    size_t a_count = (size_t)m * k, b_count = (size_t)k * n, out_count = (size_t)m * n;
    float *device = nullptr;
    cudaError_t error = cudaMalloc(&device, (a_count + b_count + out_count) * sizeof(float));
    if (error != cudaSuccess) return error;
    float *device_b = device + a_count, *device_out = device_b + b_count;
    cudaMemcpy(device, a, a_count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(device_b, b, b_count * sizeof(float), cudaMemcpyHostToDevice);
    dim3 blocks((n + side - 1) / side, (m + side - 1) / side), threads(side, side);
    matmul_naive_elements<<<blocks, threads>>>(device, device_b, device_out, m, k, n);
    error = cudaMemcpy(out, device_out, out_count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(device);
    return error;
}
