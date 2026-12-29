/* Disjoint local micro-profile harness for binary_fuse_filter ranking only.
 * Compiled separately with: cc -std=c99 -O3 -fno-lto -DNDEBUG -Iinclude micro_profile.c -lm
 * Uses seed 0x51a7c0de (disjoint from official train/final seeds) and measures
 * resident_bytes strictly AFTER construction returns, matching upstream semantics.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "binaryfusefilter.h"

static uint64_t prof_splitmix64(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
  z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
  return z ^ (z >> 31);
}

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a;
  uint64_t y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

static uint64_t median3(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t v[3] = {a, b, c};
  qsort(v, 3, sizeof(uint64_t), cmp_u64);
  return v[1];
}

static double median3_d(double a, double b, double c) {
  if (a > b) { double t = a; a = b; b = t; }
  if (b > c) { double t = b; b = c; c = t; }
  if (a > b) { double t = a; a = b; b = t; }
  return b;
}

static void fill_keys(uint64_t *keys, uint64_t *queries, uint32_t n, uint32_t qn, uint64_t seed) {
  uint64_t st = seed;
  for (uint32_t i = 0; i < n; i++) {
    keys[i] = prof_splitmix64(&st);
  }
  for (uint32_t i = 0; i < qn; i++) {
    if ((i & 3U) == 0U) {
      queries[i] = keys[(uint32_t)(prof_splitmix64(&st) % n)];
    } else {
      queries[i] = prof_splitmix64(&st);
    }
  }
}

static int run_fuse8_profile(uint32_t n, uint32_t qn, uint64_t seed) {
  uint64_t *orig = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *work = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *queries = (uint64_t *)malloc((size_t)qn * sizeof(uint64_t));
  if (!orig || !work || !queries) {
    free(orig); free(work); free(queries);
    return 1;
  }
  fill_keys(orig, queries, n, qn, seed);

  uint64_t build_ns[3] = {0, 0, 0};
  double lookup_ns[3] = {0.0, 0.0, 0.0};
  size_t resident_bytes = 0;
  volatile uint64_t sink = 0;

  for (int rep = 0; rep < 3; rep++) {
    memcpy(work, orig, (size_t)n * sizeof(uint64_t));
    binary_fuse8_t f;
    memset(&f, 0, sizeof(f));
    uint64_t t0 = now_ns();
    if (!binary_fuse8_allocate(n, &f) || !binary_fuse8_populate(work, n, &f)) {
      binary_fuse8_free(&f);
      free(orig); free(work); free(queries);
      return 2;
    }
    uint64_t t1 = now_ns();
    build_ns[rep] = t1 - t0;

    size_t live = binary_fuse8_size_in_bytes(&f);
    if (live > resident_bytes) resident_bytes = live;

    /* Quick FN sanity check on 64 strided keys outside timed region */
    for (uint32_t i = 0; i < n; i += (n / 64U ? n / 64U : 1U)) {
      if (!binary_fuse8_contain(orig[i], &f)) {
        binary_fuse8_free(&f);
        free(orig); free(work); free(queries);
        return 3;
      }
    }

    uint64_t acc = 0;
    uint64_t q0 = now_ns();
    for (uint32_t i = 0; i < qn; i++) {
      acc += (uint64_t)binary_fuse8_contain(queries[i], &f);
    }
    uint64_t q1 = now_ns();
    sink ^= acc;
    lookup_ns[rep] = (double)(q1 - q0) / (double)qn;

    binary_fuse8_free(&f);
  }
  (void)sink;
  free(orig); free(work); free(queries);

  printf(
      "LOCAL_PROFILE8 n=%u build_ns=%llu lookup_ns=%.2f resident_bytes=%zu\n",
      n,
      (unsigned long long)median3(build_ns[0], build_ns[1], build_ns[2]),
      median3_d(lookup_ns[0], lookup_ns[1], lookup_ns[2]),
      resident_bytes);
  return 0;
}

static int run_fuse16_profile(uint32_t n, uint32_t qn, uint64_t seed) {
  uint64_t *orig = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *work = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *queries = (uint64_t *)malloc((size_t)qn * sizeof(uint64_t));
  if (!orig || !work || !queries) {
    free(orig); free(work); free(queries);
    return 1;
  }
  fill_keys(orig, queries, n, qn, seed);

  uint64_t build_ns[3] = {0, 0, 0};
  double lookup_ns[3] = {0.0, 0.0, 0.0};
  size_t resident_bytes = 0;
  volatile uint64_t sink = 0;

  for (int rep = 0; rep < 3; rep++) {
    memcpy(work, orig, (size_t)n * sizeof(uint64_t));
    binary_fuse16_t f;
    memset(&f, 0, sizeof(f));
    uint64_t t0 = now_ns();
    if (!binary_fuse16_allocate(n, &f) || !binary_fuse16_populate(work, n, &f)) {
      binary_fuse16_free(&f);
      free(orig); free(work); free(queries);
      return 2;
    }
    uint64_t t1 = now_ns();
    build_ns[rep] = t1 - t0;

    size_t live = binary_fuse16_size_in_bytes(&f);
    if (live > resident_bytes) resident_bytes = live;

    for (uint32_t i = 0; i < n; i += (n / 64U ? n / 64U : 1U)) {
      if (!binary_fuse16_contain(orig[i], &f)) {
        binary_fuse16_free(&f);
        free(orig); free(work); free(queries);
        return 3;
      }
    }

    uint64_t acc = 0;
    uint64_t q0 = now_ns();
    for (uint32_t i = 0; i < qn; i++) {
      acc += (uint64_t)binary_fuse16_contain(queries[i], &f);
    }
    uint64_t q1 = now_ns();
    sink ^= acc;
    lookup_ns[rep] = (double)(q1 - q0) / (double)qn;

    binary_fuse16_free(&f);
  }
  (void)sink;
  free(orig); free(work); free(queries);

  printf(
      "LOCAL_PROFILE16 n=%u build_ns=%llu lookup_ns=%.2f resident_bytes=%zu\n",
      n,
      (unsigned long long)median3(build_ns[0], build_ns[1], build_ns[2]),
      median3_d(lookup_ns[0], lookup_ns[1], lookup_ns[2]),
      resident_bytes);
  return 0;
}

int main(void) {
  int rc8 = run_fuse8_profile(250000U, 262144U, UINT64_C(0x51a7c0de00000008));
  if (rc8 != 0) {
    fprintf(stderr, "fuse8 profile failed rc=%d\n", rc8);
    return rc8;
  }
  int rc16 = run_fuse16_profile(250000U, 262144U, UINT64_C(0x51a7c0de00000016));
  if (rc16 != 0) {
    fprintf(stderr, "fuse16 profile failed rc=%d\n", rc16);
    return rc16;
  }
  return 0;
}
