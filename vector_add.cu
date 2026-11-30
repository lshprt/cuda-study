#include <cstdio>
#include <cuda_runtime.h>

// A function in GPU (Kernel), a thread matches with an element
__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; // my entire number
  if (i < n)
    c[i] = a[i] + b[i]; // nothing to do on remain threads
}

int main() {
  const int n = 1000;
  size_t bytes = n * sizeof(float);

  // 1. Ready to host(CPU) memory
  float* h_a = new float[n];
  float* h_b = new float[n];
  float* h_c = new float[n];

  for (int i = 0; i < n; ++i) {
    h_a[i] = i;
    h_b[i] = 2 * i;
  }

  // 2. Allocate device(GPU) memory
  float *d_a, *d_b, *d_c;
  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);

  // 3. host -> device copied
  cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

  // 4. Execute kernel <<<number of blocks, number of threads of each block>>>
  int threads = 256;
  int blocks = (n + threads - 1) / threads; // division with rounding-up
  vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    printf("launch error: %s\n", cudaGetErrorString(err));

  // 5. device -> host copied (after kernel ends)
  cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

  // 6. Check the result : c[i] must be 3i
  int errors = 0;

  for (int i = 0; i < n; ++i) {
    if (h_c[i] != 3.0f * i)
      ++errors;
  }
  
  printf("blocks=%d threads=%d total=%d errors=%d\n", blocks, threads, blocks * threads, errors);

  // 7. clear
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  delete[] h_a;
  delete[] h_b;
  delete[] h_c;

  return 0;
}