# CUDA Study

Learning CUDA C++ following the NVIDIA CUDA Programming Guide (CUDA 13.4).
GPU: NVIDIA GeForce RTX 4080 (CC 8.9, 76 SMs, 16 GB)

## 01. Vector Add

First kernel: element-wise addition of two float arrays, one thread per element.

### Experiment: block size vs. memory bandwidth

n = 2^24 floats, average of 100 runs, measured with cudaEvent.

| threads/block | avg (ms) | GB/s  |
|--------------:|---------:|------:|
| 8             | 1.0078   | 199.8 |
| 16            | 0.5049   | 398.7 |
| 32            | 0.3228   | 623.7 |
| 64            | 0.3156   | 637.8 |
| 128           | 0.3141   | 641.0 |
| 256           | 0.3142   | 640.9 |
| 512           | 0.3144   | 640.4 |
| 1024          | 0.3146   | 640.0 |

### Observations

- The kernel is memory-bound: 1 add per 12 bytes moved. (2 reads, 1 write)
  It reaches ~640 GB/s, about 89% of the theoretical ~717 GB/s.
- SM limits: 1536 threads/SM, 24 blocks/SM, so blocks need at least
  64 threads to fill an SM.
- Below 64, there are not enough memory requests in flight, so bandwidth
  scales with thread count (8 → 16 doubles it). Blocks of 8 and 16 also
  leave part of each 32-thread warp empty.
- At 64 and above, bandwidth flattens at the memory limit.