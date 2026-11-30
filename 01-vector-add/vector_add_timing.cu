#include <cstdio>
#include <cuda_runtime.h>

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; 
  if (i < n)
    c[i] = a[i] + b[i]; 
}

int main() {
  const int n = 1 << 24;
  size_t bytes = n * sizeof(float);

  float* h_a = new float[n];
  float* h_b = new float[n];
  float* h_c = new float[n];
  
  for (int i = 0; i < n; ++i) {
    h_a[i] = 1.0f;
    h_b[i] = 2.0f;
  }

  float *d_a, *d_b, *d_c;
  cudaMalloc(&d_a, bytes);
  cudaMalloc(&d_b, bytes);
  cudaMalloc(&d_c, bytes);
  cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

  // timer
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  int sizes[] = {8, 16, 32, 64, 128, 256, 512, 1024};
  const int reps = 100;

  printf("threads  blocks     avg_ms   GB/s\n");
  for (int threads : sizes) {
    int blocks = (n + threads - 1) / threads;

    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n); // warm-up (first execution slower)
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int r = 0; r < reps; ++r) 
      vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop); // wait for stop execution over

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    float avg = ms / reps;
    double gbps = 3.0 * bytes / (avg / 1000.0) / 1e9; // 2 reads + 1 write

    printf("%7d  %7d  %8.4f  %6.1f\n", threads, blocks, avg, gbps);
  }

  // Verifying result (all of cells are 3)
  cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

  int errors = 0;
  for (int i = 0; i < n; ++i) {
    if (h_c[i] != 3.0f)
      ++errors;
  }

  printf("errors=%d\n", errors);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  delete[] h_a;
  delete[] h_b;
  delete[] h_c;

  // check the limit
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("SMs=%d maxThreads/SM=%d maxBlocks/SM=%d\n",
       p.multiProcessorCount, p.maxThreadsPerMultiProcessor,
       p.maxBlocksPerMultiProcessor);

  return 0;
}