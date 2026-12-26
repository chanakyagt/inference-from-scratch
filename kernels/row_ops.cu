#include "common.h"

#define THREADS 256

__device__ float block_reduce(float *shared, float value, bool take_max) {
    int t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
    for (int half = THREADS / 2; half > 0; half /= 2) {
        if (t < half) shared[t] = take_max ? fmaxf(shared[t], shared[t + half]) : shared[t] + shared[t + half];
        __syncthreads();
    }
    float result = shared[0];
    __syncthreads();
    return result;
}

__global__ void softmax_rows(float *x, int cols) {
    __shared__ float shared[THREADS];
    float *row = x + (size_t)blockIdx.x * cols;
    float peak = -INFINITY, total = 0.0f;
    for (int i = threadIdx.x; i < cols; i += THREADS) peak = fmaxf(peak, row[i]);
    peak = block_reduce(shared, peak, true);
    for (int i = threadIdx.x; i < cols; i += THREADS) total += row[i] = expf(row[i] - peak);
    total = block_reduce(shared, total, false);
    for (int i = threadIdx.x; i < cols; i += THREADS) row[i] /= total;
}

__global__ void rms_norm_rows(float *x, const float *weight, int cols, float eps) {
    __shared__ float shared[THREADS];
    float *row = x + (size_t)blockIdx.x * cols;
    float total = 0.0f;
    for (int i = threadIdx.x; i < cols; i += THREADS) total += row[i] * row[i];
    float rms = sqrtf(block_reduce(shared, total, false) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += THREADS) row[i] = row[i] / rms * weight[i];
}

EXPORT int softmax(const float *x, float *out, int rows, int cols) {
    size_t bytes = (size_t)rows * cols * sizeof(float);
    float *device = nullptr;
    cudaError_t error = cudaMalloc(&device, bytes);
    if (error != cudaSuccess) return error;
    cudaMemcpy(device, x, bytes, cudaMemcpyHostToDevice);
    softmax_rows<<<rows, THREADS>>>(device, cols);
    error = cudaMemcpy(out, device, bytes, cudaMemcpyDeviceToHost);
    cudaFree(device);
    return error;
}

EXPORT int rms_norm(const float *x, const float *weight, float *out, int rows, int cols, float eps) {
    size_t count = (size_t)rows * cols, bytes = count * sizeof(float);
    float *device = nullptr;
    cudaError_t error = cudaMalloc(&device, bytes + cols * sizeof(float));
    if (error != cudaSuccess) return error;
    cudaMemcpy(device, x, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device + count, weight, cols * sizeof(float), cudaMemcpyHostToDevice);
    rms_norm_rows<<<rows, THREADS>>>(device, device + count, cols, eps);
    error = cudaMemcpy(out, device, bytes, cudaMemcpyDeviceToHost);
    cudaFree(device);
    return error;
}
