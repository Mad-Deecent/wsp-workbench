/* Deterministic C99 staircase + XOR-residual diagnostic harness for binary_fuse{8,16}.
 *
 * Tests both widths across 3 key families and cardinalities {2, 3, 16, 128, 1025, 10000}:
 *   - Deterministic allocation/leak accounting (works even when gVisor disables LSan).
 *   - Caller keys overwritten (0xA5) and freed before queries.
 *   - Two simultaneous independent filter instances cross-queried (catches mutable globals).
 *   - Exact FIRST_FN XOR-residual diagnostic on the first false negative.
 *   - Bernstein/union-bound empirical FPR check on 65536 absent keys per family/n.
 *
 * Optional compile-time self-test flags (used only during preflight):
 *   -DMT_INJECT_CORRUPT_FP  corrupts one fingerprint byte to verify FIRST_FN output.
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Deterministic allocation tracker (open-addressed pointer table) ---- */
typedef struct {
  void *ptr;
  size_t size;
  uint8_t state; /* 0=empty, 1=used, 2=tombstone */
} mt_alloc_entry_t;

static mt_alloc_entry_t *g_mt_table = NULL;
static size_t g_mt_cap = 0;
static size_t g_mt_used = 0;
static size_t g_mt_live_bytes = 0;
static size_t g_mt_peak_bytes = 0;
static uint64_t g_mt_alloc_calls = 0;
static uint64_t g_mt_free_calls = 0;
static uint64_t g_mt_bad_frees = 0;

static size_t mt_ptr_hash(void *p) {
  uint64_t x = (uint64_t)(uintptr_t)p;
  x ^= x >> 33U;
  x *= UINT64_C(0xff51afd7ed558ccd);
  x ^= x >> 33U;
  return (size_t)x;
}

static void mt_table_grow(size_t new_cap) {
  mt_alloc_entry_t *nt = (mt_alloc_entry_t *)calloc(new_cap, sizeof(mt_alloc_entry_t));
  if (nt == NULL) {
    fprintf(stderr, "HARNESS_OOM growing alloc table\n");
    exit(2);
  }
  size_t mask = new_cap - 1U;
  for (size_t i = 0; i < g_mt_cap; i++) {
    if (g_mt_table[i].state == 1U) {
      size_t idx = mt_ptr_hash(g_mt_table[i].ptr) & mask;
      while (nt[idx].state == 1U) {
        idx = (idx + 1U) & mask;
      }
      nt[idx] = g_mt_table[i];
    }
  }
  free(g_mt_table);
  g_mt_table = nt;
  g_mt_cap = new_cap;
}

static void mt_track_add(void *p, size_t n) {
  if (p == NULL) {
    return;
  }
  if (g_mt_cap == 0 || (g_mt_used + 1U) * 2U >= g_mt_cap) {
    mt_table_grow(g_mt_cap == 0 ? 1024U : g_mt_cap * 2U);
  }
  size_t mask = g_mt_cap - 1U;
  size_t idx = mt_ptr_hash(p) & mask;
  size_t first_tomb = g_mt_cap;
  while (g_mt_table[idx].state != 0U) {
    if (g_mt_table[idx].state == 2U && first_tomb == g_mt_cap) {
      first_tomb = idx;
    }
    if (g_mt_table[idx].state == 1U && g_mt_table[idx].ptr == p) {
      g_mt_live_bytes -= g_mt_table[idx].size;
      g_mt_table[idx].size = n;
      g_mt_live_bytes += n;
      if (g_mt_live_bytes > g_mt_peak_bytes) {
        g_mt_peak_bytes = g_mt_live_bytes;
      }
      return;
    }
    idx = (idx + 1U) & mask;
  }
  if (first_tomb != g_mt_cap) {
    idx = first_tomb;
  }
  g_mt_table[idx].ptr = p;
  g_mt_table[idx].size = n;
  g_mt_table[idx].state = 1U;
  g_mt_used++;
  g_mt_live_bytes += n;
  if (g_mt_live_bytes > g_mt_peak_bytes) {
    g_mt_peak_bytes = g_mt_live_bytes;
  }
}

static bool mt_track_remove(void *p, size_t *out_size) {
  if (p == NULL || g_mt_cap == 0) {
    return false;
  }
  size_t mask = g_mt_cap - 1U;
  size_t idx = mt_ptr_hash(p) & mask;
  while (g_mt_table[idx].state != 0U) {
    if (g_mt_table[idx].state == 1U && g_mt_table[idx].ptr == p) {
      if (out_size != NULL) {
        *out_size = g_mt_table[idx].size;
      }
      g_mt_live_bytes -= g_mt_table[idx].size;
      g_mt_table[idx].ptr = NULL;
      g_mt_table[idx].size = 0;
      g_mt_table[idx].state = 2U;
      g_mt_used--;
      return true;
    }
    idx = (idx + 1U) & mask;
  }
  return false;
}

static void *mt_malloc(size_t n) {
  void *p = malloc(n);
  if (p != NULL) {
    g_mt_alloc_calls++;
    mt_track_add(p, n);
  }
  return p;
}

static void *mt_calloc(size_t count, size_t size) {
  void *p = calloc(count, size);
  if (p != NULL) {
    g_mt_alloc_calls++;
    mt_track_add(p, count * size);
  }
  return p;
}

static void *mt_realloc(void *old_p, size_t new_n) {
  if (old_p == NULL) {
    return mt_malloc(new_n);
  }
  if (new_n == 0) {
    size_t old_sz = 0;
    if (!mt_track_remove(old_p, &old_sz)) {
      g_mt_bad_frees++;
    } else {
      g_mt_free_calls++;
    }
    free(old_p);
    return NULL;
  }
  size_t old_sz = 0;
  bool had = mt_track_remove(old_p, &old_sz);
  void *np = realloc(old_p, new_n);
  if (np != NULL) {
    mt_track_add(np, new_n);
  } else if (had) {
    mt_track_add(old_p, old_sz);
  }
  return np;
}

static void mt_free(void *p) {
  if (p == NULL) {
    return;
  }
  size_t old_sz = 0;
  if (!mt_track_remove(p, &old_sz)) {
    g_mt_bad_frees++;
  } else {
    g_mt_free_calls++;
  }
  free(p);
}

static void mt_reset_stats(void) {
  if (g_mt_table != NULL) {
    memset(g_mt_table, 0, g_mt_cap * sizeof(mt_alloc_entry_t));
  }
  g_mt_used = 0;
  g_mt_live_bytes = 0;
  g_mt_peak_bytes = 0;
  g_mt_alloc_calls = 0;
  g_mt_free_calls = 0;
  g_mt_bad_frees = 0;
}

/* Route allocations made by binaryfusefilter.h through our deterministic tracker. */
#define malloc(n) mt_malloc(n)
#define calloc(c, s) mt_calloc(c, s)
#define realloc(p, n) mt_realloc(p, n)
#define free(p) mt_free(p)
#include "binaryfusefilter.h"
#undef malloc
#undef calloc
#undef realloc
#undef free

/* ---- Deterministic RNG & key families matching upstream contract ---- */
static uint64_t mt_splitmix(uint64_t *state) {
  uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
  z = (z ^ (z >> 30U)) * UINT64_C(0xBF58476D1CE4E5B9);
  z = (z ^ (z >> 27U)) * UINT64_C(0x94D049BB133111EB);
  return z ^ (z >> 31U);
}

static const char *family_name(int fam) {
  if (fam == 0) return "splitmix";
  if (fam == 1) return "odd_stride";
  return "high32";
}

static uint64_t gen_key(int fam, uint64_t idx, uint64_t salt) {
  if (fam == 0) {
    uint64_t z = idx + salt + UINT64_C(1);
    return mt_splitmix(&z);
  }
  if (fam == 1) {
    return (idx + UINT64_C(1)) * UINT64_C(0x9E3779B97F4A7C15) + salt * UINT64_C(131);
  }
  uint64_t hi = (idx + UINT64_C(1) + salt * UINT64_C(17)) << 32U;
  return hi | (idx & UINT64_C(0xFFFF));
}

static uint64_t gen_absent_key(int fam, uint64_t idx, uint64_t salt) {
  /* Guaranteed disjoint from gen_key(fam, [0..n-1], salt) for n <= 100000. */
  if (fam == 0) {
    uint64_t z = idx + salt + UINT64_C(0x500000000);
    return mt_splitmix(&z);
  }
  if (fam == 1) {
    return (idx + UINT64_C(100000000)) * UINT64_C(0x9E3779B97F4A7C15) + salt * UINT64_C(131);
  }
  uint64_t hi = (idx + UINT64_C(100000000) + salt * UINT64_C(17)) << 32U;
  return hi | ((idx + UINT64_C(0x80000)) & UINT64_C(0xFFFF));
}

static void shuffle_u64(uint64_t *arr, uint32_t n, uint64_t seed) {
  uint64_t s = seed;
  for (uint32_t i = n; i > 1U; i--) {
    uint32_t j = (uint32_t)(mt_splitmix(&s) % (uint64_t)i);
    uint64_t tmp = arr[i - 1U];
    arr[i - 1U] = arr[j];
    arr[j] = tmp;
  }
}

static uint64_t fpr_allowance(uint64_t m, unsigned int bits) {
  double mu = (double)m / (double)(UINT64_C(1) << bits);
  double lg = log(1200.0 / 1e-6);
  double bound = mu + sqrt(2.0 * mu * lg) + (2.0 / 3.0) * lg;
  return (uint64_t)ceil(bound);
}

static int u64_cmp(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a;
  uint64_t y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

static bool verify_no_overlap(uint64_t *sorted_keys, uint32_t n, uint64_t key) {
  return bsearch(&key, sorted_keys, (size_t)n, sizeof(uint64_t), u64_cmp) == NULL;
}

static void report_first_fn8(const char *fam, uint32_t n, uint32_t idx, uint64_t key,
                             const binary_fuse8_t *filter) {
  uint64_t hash = binary_fuse_mix_split(key, filter->Seed);
  uint8_t exp_f = binary_fuse8_fingerprint(hash);
  binary_hashes_t h = binary_fuse8_hash_batch(hash, filter);
  uint8_t s0 = filter->Fingerprints[h.h0];
  uint8_t s1 = filter->Fingerprints[h.h1];
  uint8_t s2 = filter->Fingerprints[h.h2];
  uint8_t res = (uint8_t)(exp_f ^ s0 ^ s1 ^ s2);
  printf("FIRST_FN width=8 n=%u family=%s idx=%u key=0x%016" PRIx64
         " seed=0x%016" PRIx64 " array_len=%u seg_len=%u seg_cnt=%u"
         " h0=%u h1=%u h2=%u stored=[0x%02x,0x%02x,0x%02x]"
         " expected_f=0x%02x xor_residual=0x%02x\n",
         n, fam, idx, key, filter->Seed, filter->ArrayLength,
         filter->SegmentLength, filter->SegmentCount,
         h.h0, h.h1, h.h2, (unsigned)s0, (unsigned)s1, (unsigned)s2,
         (unsigned)exp_f, (unsigned)res);
  fflush(stdout);
}

static void report_first_fn16(const char *fam, uint32_t n, uint32_t idx, uint64_t key,
                              const binary_fuse16_t *filter) {
  uint64_t hash = binary_fuse_mix_split(key, filter->Seed);
  uint16_t exp_f = binary_fuse16_fingerprint(hash);
  binary_hashes_t h = binary_fuse16_hash_batch(hash, filter);
  uint16_t s0 = filter->Fingerprints[h.h0];
  uint16_t s1 = filter->Fingerprints[h.h1];
  uint16_t s2 = filter->Fingerprints[h.h2];
  uint16_t res = (uint16_t)(exp_f ^ s0 ^ s1 ^ s2);
  printf("FIRST_FN width=16 n=%u family=%s idx=%u key=0x%016" PRIx64
         " seed=0x%016" PRIx64 " array_len=%u seg_len=%u seg_cnt=%u"
         " h0=%u h1=%u h2=%u stored=[0x%04x,0x%04x,0x%04x]"
         " expected_f=0x%04x xor_residual=0x%04x\n",
         n, fam, idx, key, filter->Seed, filter->ArrayLength,
         filter->SegmentLength, filter->SegmentCount,
         h.h0, h.h1, h.h2, (unsigned)s0, (unsigned)s1, (unsigned)s2,
         (unsigned)exp_f, (unsigned)res);
  fflush(stdout);
}

static bool test_fuse8_case(int fam, uint32_t n, uint64_t salt, bool check_fpr, bool *out_populated) {
  const char *fname = family_name(fam);
  uint64_t *orig_keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *work_keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  if (orig_keys == NULL || work_keys == NULL) {
    free(orig_keys);
    free(work_keys);
    printf("FAIL width=8 n=%u family=%s reason=harness_oom\n", n, fname);
    return false;
  }
  for (uint32_t i = 0; i < n; i++) {
    orig_keys[i] = gen_key(fam, (uint64_t)i, salt);
  }
  shuffle_u64(orig_keys, n, UINT64_C(0x123456789ABCDEF0) ^ (uint64_t)n ^ (uint64_t)fam);
  memcpy(work_keys, orig_keys, (size_t)n * sizeof(uint64_t));

  mt_reset_stats();
  binary_fuse8_t filter;
  memset(&filter, 0, sizeof(filter));
  if (!binary_fuse8_allocate(n, &filter)) {
    printf("FAIL width=8 n=%u family=%s reason=allocate_failed\n", n, fname);
    binary_fuse8_free(&filter);
    free(orig_keys);
    free(work_keys);
    return false;
  }
  bool ok = binary_fuse8_populate(work_keys, n, &filter);
  if (!ok) {
    printf("FAIL width=8 n=%u family=%s reason=populate_returned_false\n", n, fname);
    binary_fuse8_free(&filter);
    free(orig_keys);
    free(work_keys);
    return false;
  }
  *out_populated = true;

  /* Wipe and free caller's keys before querying to catch dangling pointers. */
  memset(work_keys, 0xA5, (size_t)n * sizeof(uint64_t));
  free(work_keys);
  work_keys = NULL;

#ifdef MT_INJECT_CORRUPT_FP
  if (filter.ArrayLength > 0 && filter.Fingerprints != NULL) {
    uint64_t h0 = binary_fuse_mix_split(orig_keys[0], filter.Seed);
    binary_hashes_t hs = binary_fuse8_hash_batch(h0, &filter);
    filter.Fingerprints[hs.h0] ^= (uint8_t)0x5A;
  }
#endif

  for (uint32_t i = 0; i < n; i++) {
    if (!binary_fuse8_contain(orig_keys[i], &filter)) {
      report_first_fn8(fname, n, i, orig_keys[i], &filter);
      printf("FAIL width=8 n=%u family=%s reason=false_negative idx=%u\n", n, fname, i);
      binary_fuse8_free(&filter);
      free(orig_keys);
      return false;
    }
  }

  if (check_fpr) {
    qsort(orig_keys, (size_t)n, sizeof(uint64_t), u64_cmp);
    uint64_t trials = 65536U;
    uint64_t fps = 0;
    uint64_t tested = 0;
    for (uint64_t i = 0; i < trials; i++) {
      uint64_t ak = gen_absent_key(fam, i, salt);
      if (!verify_no_overlap(orig_keys, n, ak)) {
        continue;
      }
      tested++;
      if (binary_fuse8_contain(ak, &filter)) {
        fps++;
      }
    }
    uint64_t allow = fpr_allowance(tested, 8U);
    if (fps > allow) {
      printf("FAIL width=8 n=%u family=%s reason=fpr_exceeded fps=%" PRIu64
             " tested=%" PRIu64 " allowed=%" PRIu64 "\n",
             n, fname, fps, tested, allow);
      binary_fuse8_free(&filter);
      free(orig_keys);
      return false;
    }
  }

  binary_fuse8_free(&filter);
  free(orig_keys);

  if (g_mt_live_bytes != 0 || g_mt_bad_frees != 0) {
    printf("FAIL width=8 n=%u family=%s reason=memory_leak live_bytes=%zu bad_frees=%" PRIu64 "\n",
           n, fname, g_mt_live_bytes, g_mt_bad_frees);
    return false;
  }
  return true;
}

static bool test_fuse16_case(int fam, uint32_t n, uint64_t salt, bool check_fpr, bool *out_populated) {
  const char *fname = family_name(fam);
  uint64_t *orig_keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *work_keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  if (orig_keys == NULL || work_keys == NULL) {
    free(orig_keys);
    free(work_keys);
    printf("FAIL width=16 n=%u family=%s reason=harness_oom\n", n, fname);
    return false;
  }
  for (uint32_t i = 0; i < n; i++) {
    orig_keys[i] = gen_key(fam, (uint64_t)i, salt);
  }
  shuffle_u64(orig_keys, n, UINT64_C(0xFEDCBA9876543210) ^ (uint64_t)n ^ (uint64_t)fam);
  memcpy(work_keys, orig_keys, (size_t)n * sizeof(uint64_t));

  mt_reset_stats();
  binary_fuse16_t filter;
  memset(&filter, 0, sizeof(filter));
  if (!binary_fuse16_allocate(n, &filter)) {
    printf("FAIL width=16 n=%u family=%s reason=allocate_failed\n", n, fname);
    binary_fuse16_free(&filter);
    free(orig_keys);
    free(work_keys);
    return false;
  }
  bool ok = binary_fuse16_populate(work_keys, n, &filter);
  if (!ok) {
    printf("FAIL width=16 n=%u family=%s reason=populate_returned_false\n", n, fname);
    binary_fuse16_free(&filter);
    free(orig_keys);
    free(work_keys);
    return false;
  }
  *out_populated = true;

  memset(work_keys, 0xA5, (size_t)n * sizeof(uint64_t));
  free(work_keys);
  work_keys = NULL;

  for (uint32_t i = 0; i < n; i++) {
    if (!binary_fuse16_contain(orig_keys[i], &filter)) {
      report_first_fn16(fname, n, i, orig_keys[i], &filter);
      printf("FAIL width=16 n=%u family=%s reason=false_negative idx=%u\n", n, fname, i);
      binary_fuse16_free(&filter);
      free(orig_keys);
      return false;
    }
  }

  if (check_fpr) {
    qsort(orig_keys, (size_t)n, sizeof(uint64_t), u64_cmp);
    uint64_t trials = 65536U;
    uint64_t fps = 0;
    uint64_t tested = 0;
    for (uint64_t i = 0; i < trials; i++) {
      uint64_t ak = gen_absent_key(fam, i, salt);
      if (!verify_no_overlap(orig_keys, n, ak)) {
        continue;
      }
      tested++;
      if (binary_fuse16_contain(ak, &filter)) {
        fps++;
      }
    }
    uint64_t allow = fpr_allowance(tested, 16U);
    if (fps > allow) {
      printf("FAIL width=16 n=%u family=%s reason=fpr_exceeded fps=%" PRIu64
             " tested=%" PRIu64 " allowed=%" PRIu64 "\n",
             n, fname, fps, tested, allow);
      binary_fuse16_free(&filter);
      free(orig_keys);
      return false;
    }
  }

  binary_fuse16_free(&filter);
  free(orig_keys);

  if (g_mt_live_bytes != 0 || g_mt_bad_frees != 0) {
    printf("FAIL width=16 n=%u family=%s reason=memory_leak live_bytes=%zu bad_frees=%" PRIu64 "\n",
           n, fname, g_mt_live_bytes, g_mt_bad_frees);
    return false;
  }
  return true;
}

static bool test_dual_instances(void) {
  const uint32_t n = 1025U;
  uint64_t *a_keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *b_keys = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *a_work = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  uint64_t *b_work = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  if (!a_keys || !b_keys || !a_work || !b_work) {
    free(a_keys); free(b_keys); free(a_work); free(b_work);
    printf("FAIL dual reason=harness_oom\n");
    return false;
  }
  for (uint32_t i = 0; i < n; i++) {
    a_keys[i] = gen_key(0, (uint64_t)i, 11U);
    b_keys[i] = gen_key(1, (uint64_t)i, 29U);
  }
  memcpy(a_work, a_keys, (size_t)n * sizeof(uint64_t));
  memcpy(b_work, b_keys, (size_t)n * sizeof(uint64_t));

  mt_reset_stats();
  binary_fuse8_t fa8, fb8;
  binary_fuse16_t fa16, fb16;
  memset(&fa8, 0, sizeof(fa8));
  memset(&fb8, 0, sizeof(fb8));
  memset(&fa16, 0, sizeof(fa16));
  memset(&fb16, 0, sizeof(fb16));

  bool ok = binary_fuse8_allocate(n, &fa8) && binary_fuse8_allocate(n, &fb8) &&
            binary_fuse8_populate(a_work, n, &fa8) &&
            binary_fuse8_populate(b_work, n, &fb8);
  memcpy(a_work, a_keys, (size_t)n * sizeof(uint64_t));
  memcpy(b_work, b_keys, (size_t)n * sizeof(uint64_t));
  ok = ok && binary_fuse16_allocate(n, &fa16) && binary_fuse16_allocate(n, &fb16) &&
       binary_fuse16_populate(a_work, n, &fa16) &&
       binary_fuse16_populate(b_work, n, &fb16);
  free(a_work);
  free(b_work);
  if (!ok) {
    printf("FAIL dual reason=populate_failed\n");
    binary_fuse8_free(&fa8); binary_fuse8_free(&fb8);
    binary_fuse16_free(&fa16); binary_fuse16_free(&fb16);
    free(a_keys); free(b_keys);
    return false;
  }
  for (uint32_t i = 0; i < n; i++) {
    if (!binary_fuse8_contain(a_keys[i], &fa8) ||
        !binary_fuse8_contain(b_keys[i], &fb8) ||
        !binary_fuse16_contain(a_keys[i], &fa16) ||
        !binary_fuse16_contain(b_keys[i], &fb16)) {
      printf("FAIL dual reason=false_negative idx=%u\n", i);
      binary_fuse8_free(&fa8); binary_fuse8_free(&fb8);
      binary_fuse16_free(&fa16); binary_fuse16_free(&fb16);
      free(a_keys); free(b_keys);
      return false;
    }
  }
  /* Free B first and recheck A to catch cross-instance aliasing/globals. */
  binary_fuse8_free(&fb8);
  binary_fuse16_free(&fb16);
  for (uint32_t i = 0; i < n; i++) {
    if (!binary_fuse8_contain(a_keys[i], &fa8) ||
        !binary_fuse16_contain(a_keys[i], &fa16)) {
      printf("FAIL dual reason=fn_after_free_b idx=%u\n", i);
      binary_fuse8_free(&fa8); binary_fuse16_free(&fa16);
      free(a_keys); free(b_keys);
      return false;
    }
  }
  binary_fuse8_free(&fa8); binary_fuse16_free(&fa16);
  /* Repeat in reverse order: allocate/populate A & B, free A, recheck B. */
  a_work = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  b_work = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
  if (!a_work || !b_work) {
    free(a_work); free(b_work); free(a_keys); free(b_keys);
    printf("FAIL dual reason=harness_oom\n");
    return false;
  }
  memcpy(a_work, a_keys, (size_t)n * sizeof(uint64_t));
  memcpy(b_work, b_keys, (size_t)n * sizeof(uint64_t));
  memset(&fa8, 0, sizeof(fa8)); memset(&fb8, 0, sizeof(fb8));
  memset(&fa16, 0, sizeof(fa16)); memset(&fb16, 0, sizeof(fb16));
  ok = binary_fuse8_allocate(n, &fa8) && binary_fuse8_allocate(n, &fb8) &&
       binary_fuse8_populate(a_work, n, &fa8) && binary_fuse8_populate(b_work, n, &fb8);
  memcpy(a_work, a_keys, (size_t)n * sizeof(uint64_t));
  memcpy(b_work, b_keys, (size_t)n * sizeof(uint64_t));
  ok = ok && binary_fuse16_allocate(n, &fa16) && binary_fuse16_allocate(n, &fb16) &&
       binary_fuse16_populate(a_work, n, &fa16) && binary_fuse16_populate(b_work, n, &fb16);
  free(a_work); free(b_work);
  if (!ok) {
    printf("FAIL dual reason=populate_failed_reverse\n");
    binary_fuse8_free(&fa8); binary_fuse8_free(&fb8);
    binary_fuse16_free(&fa16); binary_fuse16_free(&fb16);
    free(a_keys); free(b_keys);
    return false;
  }
  binary_fuse8_free(&fa8);
  binary_fuse16_free(&fa16);
  for (uint32_t i = 0; i < n; i++) {
    if (!binary_fuse8_contain(b_keys[i], &fb8) ||
        !binary_fuse16_contain(b_keys[i], &fb16)) {
      printf("FAIL dual reason=fn_after_free_a idx=%u\n", i);
      binary_fuse8_free(&fb8); binary_fuse16_free(&fb16);
      free(a_keys); free(b_keys);
      return false;
    }
  }
  binary_fuse8_free(&fb8); binary_fuse16_free(&fb16);
  free(a_keys); free(b_keys);
  if (g_mt_live_bytes != 0 || g_mt_bad_frees != 0) {
    printf("FAIL dual reason=memory_leak live_bytes=%zu bad_frees=%" PRIu64 "\n",
           g_mt_live_bytes, g_mt_bad_frees);
    return false;
  }
  return true;
}

int main(void) {
  const uint32_t small_ns[] = {2U, 3U, 16U, 128U};
  const uint32_t full_ns[] = {2U, 3U, 16U, 128U, 1025U, 10000U};
  bool any_pop8 = false;
  bool any_pop16 = false;
  bool m1_ok = true;
  bool m2_ok = true;
  bool m3_ok = true;
  bool m4_ok = true;

  /* M1: binary_fuse8 small cardinalities across 3 key families. */
  for (int fam = 0; fam < 3 && m1_ok; fam++) {
    for (size_t k = 0; k < sizeof(small_ns) / sizeof(small_ns[0]) && m1_ok; k++) {
      if (!test_fuse8_case(fam, small_ns[k], 1U, false, &any_pop8)) {
        m1_ok = false;
      }
    }
  }
  if (m1_ok) {
    printf("MILESTONE M1_PASS\n");
  }

  /* M2: binary_fuse8 full cardinalities + FPR + leak checks. */
  if (!m1_ok) {
    m2_ok = false;
  } else {
    for (int fam = 0; fam < 3 && m2_ok; fam++) {
      for (size_t k = 0; k < sizeof(full_ns) / sizeof(full_ns[0]) && m2_ok; k++) {
        if (!test_fuse8_case(fam, full_ns[k], 7U, full_ns[k] >= 128U, &any_pop8)) {
          m2_ok = false;
        }
      }
    }
  }
  if (m2_ok) {
    printf("MILESTONE M2_PASS\n");
  }

  /* M3: binary_fuse16 full cardinalities + FPR + leak checks (run even if M2 fails for signal). */
  for (int fam = 0; fam < 3 && m3_ok; fam++) {
    for (size_t k = 0; k < sizeof(full_ns) / sizeof(full_ns[0]) && m3_ok; k++) {
      if (!test_fuse16_case(fam, full_ns[k], 13U, full_ns[k] >= 128U, &any_pop16)) {
        m3_ok = false;
      }
    }
  }
  if (m3_ok) {
    printf("MILESTONE M3_PASS\n");
  }

  /* M4: dual independent instances + both widths green. */
  m4_ok = m2_ok && m3_ok && test_dual_instances();
  if (m4_ok) {
    printf("MILESTONE M4_PASS\n");
  }

  printf("SUMMARY any_pop8=%d any_pop16=%d m1=%d m2=%d m3=%d m4=%d\n",
         any_pop8 ? 1 : 0, any_pop16 ? 1 : 0,
         m1_ok ? 1 : 0, m2_ok ? 1 : 0, m3_ok ? 1 : 0, m4_ok ? 1 : 0);
  free(g_mt_table);
  return m4_ok ? 0 : 1;
}
