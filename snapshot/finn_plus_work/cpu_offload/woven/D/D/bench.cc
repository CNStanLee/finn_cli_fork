// Copyright (C) 2026, Changhong Li
// CPU offload experiment (HiPEAC, 2026-12-08): one JSC MLP on one CPU core, as plain dense C (every weight, zeros
// included) and as the da4ml adder graph emitted as C++ (alkaid HLSModel). Every output is checked against the
// integer network (vectors.bin from make_kernels.py). The timed regions are the loops of run_dense() and run_da();
// Clava (offload.js) inserts the timers around them and removes the HLS pragmas of the kernel.
// HAVE_DAN: the same da4ml graph as native-integer C (emit_c.py), which Clava can parse (it cannot parse ap_fixed).
// build: g++ -O3 -march=native -std=c++17 -I<net dir> -I<net dir>/da/src -I<net dir>/da/src/static/ap_types [-DHAVE_DA]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "dense.h"
#include "da_native.h"
#include <chrono>
#include <iostream>
static int n;
static int n_in;
static int n_out;
static std::vector<int32_t> X;
static std::vector<int32_t> Y;
static long check_dense() {
   long err = 0;
   int32_t o[8];
   for(int s = 0; s < n; s++) {
      dense_fn(&X[s * n_in], o);
      for(int k = 0; k < n_out; k++)
         err += o[k] != Y[s * n_out + k];
   }
   
   return err;
}

static long long run_dense(int reps) {
   long long sum = 0;
   int32_t o[8];
   std::chrono::high_resolution_clock::time_point clava_timing_start_0;
   std::chrono::high_resolution_clock::time_point clava_timing_end_0;
   clava_timing_start_0 = std::chrono::high_resolution_clock::now();
   for(int r = 0; r < reps; r++) {
      for(int s = 0; s < n; s++) {
         dense_fn(&X[s * n_in], o);
         sum += o[0] ^ o[n_out - 1];
      }
   }
   clava_timing_end_0 = std::chrono::high_resolution_clock::now();
   long long clava_timing_duration_0 = std::chrono::duration_cast<std::chrono::nanoseconds>(clava_timing_end_0 - clava_timing_start_0).count();
   std::cout << "run_dense total time: " << clava_timing_duration_0 << "ns" << "\n";
   
   return sum;
}

static long check_dan() {
   long err = 0;
   int32_t o[8];
   for(int s = 0; s < n; s++) {
      da_fn(&X[s * n_in], o);
      for(int k = 0; k < n_out; k++)
         err += o[k] != Y[s * n_out + k];
   }
   
   return err;
}

static long long run_dan(int reps) {
   long long sum = 0;
   int32_t o[8];
   std::chrono::high_resolution_clock::time_point clava_timing_start_1;
   std::chrono::high_resolution_clock::time_point clava_timing_end_1;
   clava_timing_start_1 = std::chrono::high_resolution_clock::now();
   for(int r = 0; r < reps; r++) {
      for(int s = 0; s < n; s++) {
         da_fn(&X[s * n_in], o);
         sum += o[0] ^ o[n_out - 1];
      }
   }
   clava_timing_end_1 = std::chrono::high_resolution_clock::now();
   long long clava_timing_duration_1 = std::chrono::duration_cast<std::chrono::nanoseconds>(clava_timing_end_1 - clava_timing_start_1).count();
   std::cout << "run_dan total time: " << clava_timing_duration_1 << "ns" << "\n";
   
   return sum;
}

int main(int argc, char **argv) {
   char const *vec = argc > 1 ? argv[1] : "vectors.bin";
   int reps = argc > 2 ? atoi(argv[2]) : 50;
   FILE *f = fopen(vec, "rb");
   if(!f || fread(&n, 4, 1, f) != 1 || fread(&n_in, 4, 1, f) != 1 || fread(&n_out, 4, 1, f) != 1) return 2;
   X.resize((size_t) n * n_in);
   Y.resize((size_t) n * n_out);
   if(fread(X.data(), 4, X.size(), f) != X.size() || fread(Y.data(), 4, Y.size(), f) != Y.size()) return 3;
   fclose(f);
   printf("samples %d reps %d\n", n, reps);
   printf("dense errors %ld\n", check_dense());
   long long cd = run_dense(reps);
   printf("dense checksum %lld\n", cd);
   printf("da_native errors %ld\n", check_dan());
   long long cn = run_dan(reps);
   printf("da_native checksum %lld\n", cn);
   
   return 0;
}
