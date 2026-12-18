// What does the first "load-direction" copy cost, and where?
// Mimics vLLM order: store direction first (GPU0 -> external), then loads.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "FAIL %s line %d: %s\n", #x, __LINE__, hipGetErrorString(e_)); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const size_t FRAG = 262144; static const int N = 55;  // ~ one bank's share of a 1K prompt
static void batch(char* dst, char* src, hipStream_t st, double* submit, double* total) {
  std::vector<void*> s(N), d(N); std::vector<size_t> z(N, FRAG);
  for (int i = 0; i < N; ++i) { s[i] = src + i * FRAG; d[i] = dst + i * FRAG; }
  hipMemcpyAttributes a = {}; a.srcAccessOrder = hipMemcpySrcAccessOrderAny; size_t ai = 0, fail = 0;
  double t0 = now();
  CK(hipMemcpyBatchAsync(d.data(), s.data(), z.data(), N, &a, &ai, 1, &fail, st));
  *submit = now() - t0; CK(hipStreamSynchronize(st)); *total = now() - t0;
}
int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "src";     // h2d | gpu0 | src
  const int nb = argc > 2 ? std::atoi(argv[2]) : 7;
  const bool warm = argc > 3 && std::atoi(argv[3]);  // src mode: tiny warm-up copy per bank first
  const size_t B = FRAG * N; double sub, tot;
  CK(hipSetDevice(0)); char* g0; CK(hipMalloc(&g0, B * (nb + 1))); CK(hipMemset(g0, 1, B * (nb + 1)));
  hipStream_t s0; CK(hipStreamCreate(&s0));
  if (!std::strcmp(mode, "h2d")) {
    char* host; CK(hipHostMalloc(&host, B, 0)); std::memset(host, 2, B);
    batch(host, g0, s0, &sub, &tot); std::printf("store GPU0->host   submit %7.2f total %7.2f ms\n", sub, tot);
    batch(host, g0, s0, &sub, &tot); std::printf("store again        submit %7.2f total %7.2f ms\n", sub, tot);
    for (int i = 0; i < 3; ++i) { batch(g0, host, s0, &sub, &tot); std::printf("load host->GPU0 #%d submit %7.2f total %7.2f ms\n", i + 1, sub, tot); }
    return 0;
  }
  std::vector<char*> ext(nb); std::vector<hipStream_t> sk(nb);
  for (int k = 0; k < nb; ++k) { CK(hipSetDevice(0)); CK(hipDeviceEnablePeerAccess(k + 1, 0));
    double t0 = now(); CK(hipSetDevice(k + 1)); CK(hipDeviceEnablePeerAccess(0, 0)); CK(hipMalloc(&ext[k], B)); if (!getenv("NO_MEMSET")) CK(hipMemset(ext[k], 3, B)); CK(hipStreamCreate(&sk[k])); CK(hipDeviceSynchronize());
    std::printf("setup GPU%d (context, alloc, stream) %7.2f ms\n", k + 1, now() - t0); }
  CK(hipSetDevice(0));
  for (int k = 0; k < nb; ++k) { batch(ext[k], g0 + B * k, s0, &sub, &tot); if (k < 2) std::printf("store GPU0->GPU%d on GPU0 stream submit %7.2f total %7.2f ms\n", k + 1, sub, tot); }
  if (warm) for (int k = 0; k < nb; ++k) { CK(hipSetDevice(k + 1)); double t0 = now(); CK(hipMemcpyAsync(ext[k] + FRAG, ext[k], 4096, hipMemcpyDeviceToDevice, sk[k])); CK(hipStreamSynchronize(sk[k])); std::printf("warm-up 4KiB local copy on GPU%d %7.2f ms\n", k + 1, now() - t0); }
  for (int i = 0; i < 3; ++i) { double ssum = 0, tsum = 0;
    for (int k = 0; k < nb; ++k) { const bool src = !std::strcmp(mode, "src"); CK(hipSetDevice(src ? k + 1 : 0));
      batch(g0 + B * k, ext[k], src ? sk[k] : s0, &sub, &tot); ssum += sub; tsum += tot;
      if (i == 0) std::printf("  load #1 bank GPU%d  submit %7.2f total %7.2f ms\n", k + 1, sub, tot); }
    std::printf("load #%d (%s) all %d banks: submit %7.2f total %7.2f ms\n", i + 1, mode, nb, ssum, tsum); }
  return 0;
}
