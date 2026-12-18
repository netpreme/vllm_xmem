// Direct P2P control: how fast can ~10 GB on GPU1-7 reach GPU0, by mechanism.
// No M-Tier, no vLLM. One region per source GPU, sized like one 100K prompt.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "FAIL %s line %d: %s\n", #x, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)
struct V { unsigned long long a, b; };
__global__ void CopyK(const V* s, V* d, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] = s[i];
}
#ifndef NB_
#define NB_ 7
#endif
static const int NB = NB_;
#ifndef FRAG_
#define FRAG_ 262144
#endif
static const size_t FRAG = FRAG_, FRAGS = (114ULL * 48 * 262144) / FRAG_, BANK = FRAG * FRAGS;  // ~1.43 GB
int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 9;
  char* src[NB]; char* dst; hipStream_t s0[NB], sk[NB];
  CK(hipSetDevice(0)); CK(hipMalloc(&dst, BANK * NB));
  for (int k = 0; k < NB; ++k) { CK(hipSetDevice(0)); CK(hipDeviceEnablePeerAccess(k + 1, 0)); CK(hipStreamCreate(&s0[k]));
    CK(hipSetDevice(k + 1)); CK(hipDeviceEnablePeerAccess(0, 0)); CK(hipMalloc(&src[k], BANK)); CK(hipMemset(src[k], k + 1, BANK)); CK(hipStreamCreate(&sk[k])); CK(hipDeviceSynchronize()); }
  std::vector<void*> fs(FRAGS), fd(FRAGS); std::vector<size_t> fz(FRAGS, FRAG);
  const char* names[] = {"dma  gpu0 reads x7, 1 copy/bank", "dma  gpu1-7 write x1, 1 copy/bank", "dma  gpu0 reads x7, 256KiB batch", "dma  gpu1-7 write x1, 256KiB batch", "kern gpu0 load remote/store local", "kern gpu1-7 load local/store remote", "copy-engine gpu0 reads, 256KiB each", "copy-engine gpu1-7 write, 256KiB each"};
  const double gb = BANK * NB / 1e9;
  for (int mode = getenv("FIRST_MODE") ? atoi(getenv("FIRST_MODE")) : 0; mode < 8; ++mode) {
    const bool on_src = mode & 1;
    std::vector<double> ms;
    for (int r = -1; r < reps; ++r) {
      CK(hipSetDevice(0)); CK(hipMemset(dst, 0, BANK * NB)); CK(hipDeviceSynchronize());
      auto t0 = std::chrono::steady_clock::now();
      for (int k = 0; k < NB; ++k) {
        CK(hipSetDevice(on_src ? k + 1 : 0)); hipStream_t st = on_src ? sk[k] : s0[k]; char* d = dst + BANK * k;
        if (mode < 2) { CK(hipMemcpyAsync(d, src[k], BANK, hipMemcpyDeviceToDevice, st)); }
        else if (mode < 4) { for (size_t i = 0; i < FRAGS; ++i) { fs[i] = src[k] + i * FRAG; fd[i] = d + i * FRAG; }
          hipMemcpyAttributes a = {}; a.srcAccessOrder = hipMemcpySrcAccessOrderAny; size_t ai = 0, fail = 0;
          CK(hipMemcpyBatchAsync(fd.data(), fs.data(), fz.data(), FRAGS, &a, &ai, 1, &fail, st)); }
        else if (mode >= 6) { for (size_t i = 0; i < FRAGS; ++i) CK(hipMemcpyAsync(d + i * FRAG, src[k] + i * FRAG, FRAG, hipMemcpyDeviceToDevice, st)); }
        else { size_t n = BANK / sizeof(V); hipLaunchKernelGGL(CopyK, dim3((n + 255) / 256), dim3(256), 0, st, (const V*)src[k], (V*)d, n); CK(hipGetLastError()); }
      }
      for (int k = 0; k < NB; ++k) { CK(hipSetDevice(on_src ? k + 1 : 0)); CK(hipStreamSynchronize(on_src ? sk[k] : s0[k])); }
      double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (r >= 0) ms.push_back(t);
      CK(hipSetDevice(0));
      for (int k = 0; k < NB; ++k) { unsigned char h[3]; size_t off[3] = {0, BANK / 2 + 12345, BANK - 1};
        for (int j = 0; j < 3; ++j) CK(hipMemcpy(&h[j], dst + BANK * k + off[j], 1, hipMemcpyDeviceToHost));
        if (h[0] != k + 1 || h[1] != k + 1 || h[2] != k + 1) { std::fprintf(stderr, "DATA MISMATCH mode %d bank %d\n", mode, k); return 2; } }
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%-38s median %7.1f ms  min %7.1f  max %7.1f  => %6.1f GB/s (best %6.1f)\n", names[mode], ms[ms.size() / 2], ms.front(), ms.back(), gb / ms[ms.size() / 2] * 1e3, gb / ms.front() * 1e3);
    std::fflush(stdout);
  }
  std::printf("payload %.2f GB over %d source GPUs, data verified\n", gb, NB);
  return 0;
}
