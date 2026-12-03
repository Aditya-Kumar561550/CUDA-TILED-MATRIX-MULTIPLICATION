#include <iostream>#include <vector>#include <cuda_runtime.h>
#define TILE_WIDTH 16
// Optimized CUDA Kernel using Shared Memory Tiling to reduce Global Memory bandwidth bottleneck__global__ void tiledMatrixMulKernel(const float* __restrict__ A,                                      const float* __restrict__ B,                                      float* __restrict__ C, int N) {    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];
    int bx = blockIdx.x; int by = blockIdx.y;    int tx = threadIdx.x; int ty = threadIdx.y;
    int Row = by * TILE_WIDTH + ty;    int Col = bx * TILE_WIDTH + tx;
    float Pvalue = 0.0f;
    // Loop over the A and B tiles required to compute the C element    for (int m = 0; m < (N + TILE_WIDTH - 1) / TILE_WIDTH; ++m) {        // Collaborative loading of A and B tiles into shared memory        if (Row < N && (m * TILE_WIDTH + tx) < N)            ds_A[ty][tx] = A[Row * N + m * TILE_WIDTH + tx];        else            ds_A[ty][tx] = 0.0f;
        if (Col < N && (m * TILE_WIDTH + ty) < N)            ds_B[ty][tx] = B[(m * TILE_WIDTH + ty) * N + Col];        else            ds_B[ty][tx] = 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE_WIDTH; ++k) {            Pvalue += ds_A[ty][k] * ds_B[k][tx];        }        __syncthreads();    }
    if (Row < N && Col < N) {        C[Row * N + Col] = Pvalue;    }}
int main() {    const int N = 1024;    size_t bytes = N * N * sizeof(float);
    std::vector<float> h_A(N * N, 1.0f);    std::vector<float> h_B(N * N, 2.0f);    std::vector<float> h_C(N * N, 0.0f);
    float *d_A, *d_B, *d_C;    cudaMalloc(&d_A, bytes);    cudaMalloc(&d_B, bytes);    cudaMalloc(&d_C, bytes);
    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);    cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);    dim3 dimGrid((N + TILE_WIDTH - 1) / TILE_WIDTH, (N + TILE_WIDTH - 1) / TILE_WIDTH);
    // CUDA Events for accurate GPU execution timing    cudaEvent_t start, stop;    cudaEventCreate(&start);    cudaEventCreate(&stop);
    cudaEventRecord(start);    tiledMatrixMulKernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);    cudaEventRecord(stop);
    cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);    cudaEventSynchronize(stop);
    float milliseconds = 0;    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Matrix Size: " << N << "x" << N << std::endl;    std::cout << "Tiled SGEMM Execution Time: " << milliseconds << " ms" << std::endl;    std::cout << "Verification C[0]: " << h_C[0] << " (Expected: " << N * 2.0f << ")" << std::endl;
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);    return 0;}
