// Standalone BNNS broadcast matmul, same descriptors as mlx bnns.cpp.
// usage: bnns_bf16 <bf16|f16|f32> <transA 0|1> M K N
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// Put the buffer right before a guard page so any overread faults.
static int guard_on = 1;
static void* guarded(size_t bytes) {
  size_t pg = getpagesize();
  if (!guard_on) { char* q = malloc(bytes + (1 << 20)); return q; }
  size_t n = (bytes + pg - 1) / pg * pg;
  char* p = mmap(NULL, n + pg, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  mprotect(p + n, pg, PROT_NONE);
  return p + n - bytes;
}

int main(int argc, char** argv) {
  int esz = !strcmp(argv[1], "f32") ? 4 : 2;
  BNNSDataType dt = !strcmp(argv[1], "bf16") ? BNNSDataTypeBFloat16
      : !strcmp(argv[1], "f16") ? (BNNSDataType)(BNNSDataTypeFloatBit | 16)
      : (BNNSDataType)(BNNSDataTypeFloatBit | 32);
  int ta = atoi(argv[2]);
  size_t M = atoi(argv[3]), K = atoi(argv[4]), N = atoi(argv[5]);
  size_t lda = ta ? M : K, ldb = N, ldc = N;
  const char* g = argc > 6 ? argv[6] : "abc";
  guard_on = strchr(g, 'a') != NULL;
  void* a = guarded(M * K * esz);
  guard_on = strchr(g, 'b') != NULL;
  void* b = guarded(K * N * esz);
  guard_on = strchr(g, 'c') != NULL;
  void* c = guarded(M * N * esz);
  memset(a, 0, M * K * esz);
  memset(b, 0, K * N * esz);
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  BNNSLayerParametersBroadcastMatMul p = {
      1.0f, 0.0f, ta, false, false, false, false,
      {BNNSNDArrayFlagBackpropSet, BNNSDataLayoutRowMajorMatrix,
       {ta ? M : K, ta ? K : M}, {1, lda}, NULL, dt, NULL, dt, 1.0f, 0.0f},
      {BNNSNDArrayFlagBackpropSet, BNNSDataLayoutRowMajorMatrix,
       {N, K}, {1, ldb}, NULL, dt, NULL, dt, 1.0f, 0.0f},
      {BNNSNDArrayFlagBackpropSet, BNNSDataLayoutRowMajorMatrix,
       {N, M}, {1, ldc}, NULL, dt, NULL, dt, 1.0f, 0.0f},
  };
  BNNSFilter f = BNNSFilterCreateLayerBroadcastMatMul(&p, NULL);
  if (!f) { printf("create failed\n"); return 2; }
  int r = BNNSFilterApplyTwoInput(f, a, b, c);
  printf("apply ret %d\n", r);
  BNNSFilterDestroy(f);
  return 0;
}
