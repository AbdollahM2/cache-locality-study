/*
 * matmul_bench.c
 * Cache locality and memory access order on modern consumer CPUs.
 *
 * Times square matrix multiplication C = A * B (double precision, row-major)
 * written with six loop orders (ijk, ikj, jik, jki, kij, kji) plus one
 * cache-blocked (tiled) version, for matrix sizes from L1-resident to far
 * larger than the last-level cache.
 *
 * Design choices (see README for the reasoning):
 *  - Compiled with -O2 (NOT -O3): GCC's -O3 enables loop interchange, which
 *    could silently rewrite one loop order into another.
 *  - Sizes from 250 upwards are deliberately NOT powers of two, to avoid
 *    cache-set conflict effects that would confound the locality comparison
 *    (the three smallest sizes, 32/64/128, are powers of two).
 *  - All (size, order) configurations are run once per round, in a freshly
 *    shuffled order each round, so slow drift (heat, background tasks) is
 *    spread evenly over all configurations instead of hitting one of them.
 *  - Every result matrix is checked against the ijk result for that size.
 *  - The program pins itself to one logical CPU and raises its priority to
 *    reduce scheduling noise.
 *
 * Output: results_<COMPUTERNAME>.csv  (one row per timed run)
 *         system_<COMPUTERNAME>.txt   (CPU, caches, power state, settings)
 */

#ifndef _WIN32
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <unistd.h>
#include <cpuid.h>
#include <sched.h>
#endif

#define VERSION "1.0"

static const int SIZES[] = {32, 64, 128, 250, 500, 750, 1000, 1500};
#define NSIZES ((int)(sizeof(SIZES) / sizeof(SIZES[0])))
#define BLOCK 64
#define DEFAULT_ROUNDS 10

typedef void (*mm_fn)(int n, const double *A, const double *B, double *C);

/* ---------------- the seven kernels ---------------- */
/* All kernels assume C has been zeroed. Element (r,c) is at [r*n + c]. */

static void mm_ijk(int n, const double *A, const double *B, double *C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = C[i * n + j];
            for (int k = 0; k < n; k++)
                s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}

static void mm_jik(int n, const double *A, const double *B, double *C) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            double s = C[i * n + j];
            for (int k = 0; k < n; k++)
                s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}

static void mm_ikj(int n, const double *A, const double *B, double *C) {
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            double a = A[i * n + k];
            for (int j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];
        }
}

static void mm_kij(int n, const double *A, const double *B, double *C) {
    for (int k = 0; k < n; k++)
        for (int i = 0; i < n; i++) {
            double a = A[i * n + k];
            for (int j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];
        }
}

static void mm_jki(int n, const double *A, const double *B, double *C) {
    for (int j = 0; j < n; j++)
        for (int k = 0; k < n; k++) {
            double b = B[k * n + j];
            for (int i = 0; i < n; i++)
                C[i * n + j] += A[i * n + k] * b;
        }
}

static void mm_kji(int n, const double *A, const double *B, double *C) {
    for (int k = 0; k < n; k++)
        for (int j = 0; j < n; j++) {
            double b = B[k * n + j];
            for (int i = 0; i < n; i++)
                C[i * n + j] += A[i * n + k] * b;
        }
}

/* Blocked (tiled) version of ikj. k-blocks run in increasing order, so each
 * C element still accumulates its terms in increasing k. */
static void mm_blocked(int n, const double *A, const double *B, double *C) {
    for (int ii = 0; ii < n; ii += BLOCK)
        for (int kk = 0; kk < n; kk += BLOCK)
            for (int jj = 0; jj < n; jj += BLOCK) {
                int imax = ii + BLOCK < n ? ii + BLOCK : n;
                int kmax = kk + BLOCK < n ? kk + BLOCK : n;
                int jmax = jj + BLOCK < n ? jj + BLOCK : n;
                for (int i = ii; i < imax; i++)
                    for (int k = kk; k < kmax; k++) {
                        double a = A[i * n + k];
                        for (int j = jj; j < jmax; j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
            }
}

static const char *ORDER_NAMES[] = {"ijk", "ikj", "jik", "jki", "kij", "kji", "blocked"};
static const mm_fn ORDER_FNS[] = {mm_ijk, mm_ikj, mm_jik, mm_jki, mm_kij, mm_kji, mm_blocked};
#define NORDERS 7

/* ---------------- timing ---------------- */

static double now_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

/* ---------------- system information ---------------- */

static void cpu_brand(char *out, size_t len) {
    unsigned int r[12] = {0};
#ifdef _WIN32
    int regs[4];
    __cpuid(regs, 0x80000000);
    if ((unsigned)regs[0] >= 0x80000004u) {
        for (int i = 0; i < 3; i++) {
            __cpuid(regs, 0x80000002 + i);
            memcpy(&r[i * 4], regs, 16);
        }
    }
#else
    unsigned int a, b, c, d;
    if (__get_cpuid(0x80000000, &a, &b, &c, &d) && a >= 0x80000004u) {
        for (unsigned i = 0; i < 3; i++) {
            __get_cpuid(0x80000002 + i, &a, &b, &c, &d);
            r[i * 4] = a; r[i * 4 + 1] = b; r[i * 4 + 2] = c; r[i * 4 + 3] = d;
        }
    }
#endif
    char tmp[49];
    memcpy(tmp, r, 48);
    tmp[48] = 0;
    char *p = tmp;
    while (*p == ' ') p++;
    snprintf(out, len, "%s", *p ? p : "unknown");
    /* commas would break the CSV */
    for (char *q = out; *q; q++) if (*q == ',') *q = ';';
}

static void machine_name(char *out, size_t len) {
#ifdef _WIN32
    DWORD sz = (DWORD)len;
    if (!GetComputerNameA(out, &sz)) snprintf(out, len, "machine");
#else
    if (gethostname(out, len) != 0) snprintf(out, len, "machine");
#endif
    for (char *q = out; *q; q++)
        if (!((*q >= 'a' && *q <= 'z') || (*q >= 'A' && *q <= 'Z') || (*q >= '0' && *q <= '9') || *q == '-'))
            *q = '_';
}

static void write_system_info(FILE *f, const char *cpu, const char *machine, int pinned_cpu, int rounds) {
    fprintf(f, "matmul_bench version: %s\n", VERSION);
    fprintf(f, "machine: %s\n", machine);
    fprintf(f, "cpu: %s\n", cpu);
    time_t t = time(NULL);
    fprintf(f, "run started: %s", ctime(&t));
    fprintf(f, "rounds (repetitions per configuration): %d\n", rounds);
    fprintf(f, "block size (blocked version): %d\n", BLOCK);
    fprintf(f, "pinned to logical cpu: %d\n", pinned_cpu);
#ifdef __VERSION__
    fprintf(f, "compiler: gcc %s\n", __VERSION__);
#endif
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    fprintf(f, "logical processors: %lu\n", (unsigned long)si.dwNumberOfProcessors);

    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms))
        fprintf(f, "installed RAM (MB): %llu\n", (unsigned long long)(ms.ullTotalPhys >> 20));

    SYSTEM_POWER_STATUS ps;
    if (GetSystemPowerStatus(&ps))
        fprintf(f, "on mains power: %s\n",
                ps.ACLineStatus == 1 ? "yes" : ps.ACLineStatus == 0 ? "NO (on battery)" : "unknown");

    DWORD len = 0;
    GetLogicalProcessorInformation(NULL, &len);
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION *buf = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION *)malloc(len);
    if (buf && GetLogicalProcessorInformation(buf, &len)) {
        int n = (int)(len / sizeof(*buf));
        /* report each distinct (level, type, size) once, with how many instances */
        int seen_level[64], seen_type[64], seen_count[64];
        DWORD seen_size[64], seen_line[64];
        int nseen = 0;
        for (int i = 0; i < n; i++) {
            if (buf[i].Relationship != RelationCache) continue;
            CACHE_DESCRIPTOR *c = &buf[i].Cache;
            int found = -1;
            for (int s = 0; s < nseen; s++)
                if (seen_level[s] == c->Level && seen_type[s] == (int)c->Type && seen_size[s] == c->Size)
                    found = s;
            if (found >= 0) { seen_count[found]++; continue; }
            if (nseen < 64) {
                seen_level[nseen] = c->Level; seen_type[nseen] = (int)c->Type;
                seen_size[nseen] = c->Size; seen_line[nseen] = c->LineSize; seen_count[nseen] = 1;
                nseen++;
            }
        }
        const char *tn[] = {"unified", "instruction", "data", "trace"};
        for (int s = 0; s < nseen; s++)
            fprintf(f, "cache: L%d %s, %lu KB each, line %lu B, x%d\n", seen_level[s],
                    seen_type[s] >= 0 && seen_type[s] < 4 ? tn[seen_type[s]] : "?",
                    (unsigned long)(seen_size[s] / 1024), (unsigned long)seen_line[s], seen_count[s]);
    }
    free(buf);
#else
    fprintf(f, "logical processors: %ld\n", sysconf(_SC_NPROCESSORS_ONLN));
#endif
}

static int pin_and_prioritise(void) {
    /* Logical CPU 2 rather than 0, because the OS tends to service interrupts
     * on CPU 0. On Intel hybrid chips the performance cores are numbered
     * first, so CPU 2 is a performance core. */
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int cpu = si.dwNumberOfProcessors > 2 ? 2 : 0;
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    return cpu;
#else
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int cpu = ncpu > 2 ? 2 : 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
    return cpu;
#endif
}

/* ---------------- helpers ---------------- */

static unsigned long long rng_state = 88172645463325252ULL;
static unsigned long long rng_next(void) { /* xorshift64 */
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static double rng_unit(void) { return (rng_next() >> 11) * (1.0 / 9007199254740992.0); }

/* fixed, reproducible input values for a given size */
static void fill_inputs(int n, double *A, double *B) {
    size_t nn = (size_t)n * n;
    unsigned long long saved = rng_state;
    rng_state = 12345ULL + (unsigned long long)n;
    for (size_t i = 0; i < nn; i++) A[i] = rng_unit();
    for (size_t i = 0; i < nn; i++) B[i] = rng_unit();
    rng_state = saved;
}

static void wait_for_enter(void) {
#ifdef _WIN32
    printf("\nPress Enter to close this window...");
    fflush(stdout);
    getchar();
#endif
}

/* ---------------- main ---------------- */

int main(int argc, char **argv) {
    int rounds = DEFAULT_ROUNDS;
    int max_size_index = NSIZES; /* --quick runs only the small sizes, for testing */
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--quick") == 0) { rounds = 2; max_size_index = 5; }
        else if (strncmp(argv[a], "--rounds=", 9) == 0) rounds = atoi(argv[a] + 9);
    }
    if (rounds < 1) rounds = 1;

    char cpu[64], machine[128];
    cpu_brand(cpu, sizeof(cpu));
    machine_name(machine, sizeof(machine));
    int pinned = pin_and_prioritise();

    printf("Cache locality benchmark v%s\n", VERSION);
    printf("Machine: %s\nCPU:     %s\n\n", machine, cpu);
    printf("Please keep the laptop plugged in and leave the computer alone until it finishes.\n");
    printf("This normally takes 20-40 minutes.\n\n");

    char fname[256];
    snprintf(fname, sizeof(fname), "system_%s.txt", machine);
    FILE *sf = fopen(fname, "w");
    if (sf) { write_system_info(sf, cpu, machine, pinned, rounds); fclose(sf); }
    write_system_info(stdout, cpu, machine, pinned, rounds);
    printf("\n");

    snprintf(fname, sizeof(fname), "results_%s.csv", machine);
    FILE *out = fopen(fname, "w");
    if (!out) { printf("ERROR: cannot create %s\n", fname); wait_for_enter(); return 1; }
    fprintf(out, "machine,cpu,round,size,order,seconds,gflops,max_rel_error\n");

    /* allocate the largest matrices once and reuse them */
    int nmax = SIZES[max_size_index - 1];
    size_t cap = (size_t)nmax * nmax;
    double *A = (double *)malloc(cap * sizeof(double));
    double *B = (double *)malloc(cap * sizeof(double));
    double *C = (double *)malloc(cap * sizeof(double));
    if (!A || !B || !C) { printf("ERROR: out of memory\n"); wait_for_enter(); return 1; }

    /* warm-up: ~2 s of work so the CPU leaves its idle clock speed */
    printf("Warming up...\n");
    double t0 = now_seconds();
    for (size_t i = 0; i < cap; i++) { A[i] = rng_unit(); B[i] = rng_unit(); C[i] = 0; }
    while (now_seconds() - t0 < 2.0) { memset(C, 0, 250 * 250 * sizeof(double)); mm_ikj(250, A, B, C); }

    /* reference result for every size, computed once (untimed) with the
     * plain ikj kernel; every timed run is compared against it */
    printf("Computing reference results...\n");
    double *REF[NSIZES] = {0};
    for (int si = 0; si < max_size_index; si++) {
        int n = SIZES[si];
        size_t nn = (size_t)n * n;
        fill_inputs(n, A, B);
        REF[si] = (double *)calloc(nn, sizeof(double));
        if (!REF[si]) { printf("ERROR: out of memory\n"); wait_for_enter(); return 1; }
        mm_ikj(n, A, B, REF[si]);
    }

    /* build the list of configurations */
    int ncfg = max_size_index * NORDERS;
    int *cfg = (int *)malloc(ncfg * sizeof(int));
    int total = ncfg * rounds, done = 0, failures = 0;
    double start = now_seconds();

    for (int r = 1; r <= rounds; r++) {
        for (int c = 0; c < ncfg; c++) cfg[c] = c;
        for (int c = ncfg - 1; c > 0; c--) { /* Fisher-Yates shuffle */
            int j = (int)(rng_next() % (unsigned long long)(c + 1));
            int t = cfg[c]; cfg[c] = cfg[j]; cfg[j] = t;
        }
        for (int c = 0; c < ncfg; c++) {
            int si = cfg[c] / NORDERS, oi = cfg[c] % NORDERS, n = SIZES[si];
            size_t nn = (size_t)n * n;

            double *R = REF[si];
            fill_inputs(n, A, B);

            memset(C, 0, nn * sizeof(double));
            double t1 = now_seconds();
            ORDER_FNS[oi](n, A, B, C);
            double secs = now_seconds() - t1;

            double maxerr = 0;
            for (size_t i = 0; i < nn; i++) {
                double e = fabs(C[i] - R[i]) / (fabs(R[i]) + 1e-300);
                if (e > maxerr) maxerr = e;
            }
            if (maxerr > 1e-9) failures++;

            double gflops = 2.0 * n * (double)n * n / secs / 1e9;
            fprintf(out, "%s,%s,%d,%d,%s,%.9f,%.4f,%.3e\n", machine, cpu, r, n, ORDER_NAMES[oi], secs, gflops, maxerr);
            fflush(out);

            done++;
            double el = now_seconds() - start;
            printf("\r[%3d%%] round %d/%d  size %4d  %-7s %8.4f s  %6.2f GFLOP/s   elapsed %4.0f min   ",
                   100 * done / total, r, rounds, n, ORDER_NAMES[oi], secs, gflops, el / 60);
            fflush(stdout);
        }
    }
    fclose(out);

    printf("\n\nFinished in %.1f minutes.\n", (now_seconds() - start) / 60);
    if (failures) printf("WARNING: %d runs produced a result different from the reference!\n", failures);
    else printf("All results matched the reference calculation.\n");
    printf("Results saved to results_%s.csv and system_%s.txt (same folder as this program).\n", machine, machine);
    printf("Send both files back.\n");
    wait_for_enter();
    free(A); free(B); free(C); free(cfg);
    for (int si = 0; si < max_size_index; si++) free(REF[si]);
    return 0;
}
