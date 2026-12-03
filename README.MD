High-Performance Tiled Matrix Multiplication (SGEMM) in CUDA

## Overview
This project implements an optimized Matrix Multiplication kernel in CUDA C++ utilizing **Shared Memory Tiling** to minimize global memory bandwidth bottlenecks and maximize arithmetic intensity on NVIDIA GPUs.

## Key Optimizations Used
- **Shared Memory Tiling (`__shared__`):** Reduces redundant global memory accesses by a factor of `TILE_WIDTH` (16x).
- **Thread Synchronization (`__syncthreads()`):** Prevents race conditions during collaborative tile loading.
- **Memory Coalescing & `__restrict__`:** Ensures aligned memory reads and compiler pointer aliasing optimizations.
- **CUDA Event Profiling:** Measures exact GPU kernel execution latency in milliseconds.

## Compilation & Execution
```bash
nvcc -O3 tiled_sgemm.cu -o tiled_sgemm
./tiled_sgemm
```
