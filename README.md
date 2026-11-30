# Cache Locality and Memory Access Order on Modern Consumer CPUs

Reproducibility package for a Student Research Challenge project
(Architecture of Computers, Vistula University, 2026/27).

Author: Abdollah Mohammadi (student ID 79387)

## Research question

How much does the order of memory accesses affect execution time on current
consumer CPUs, and does the effect grow as the data exceeds each cache level,
as textbooks predict?

## What the benchmark does

`src/matmul_bench.c` multiplies two square matrices of doubles (`C = A × B`,
row-major storage) using seven implementations that perform exactly the same
arithmetic but walk through memory differently:

| Version | Innermost loop walks… | Expected locality |
|---|---|---|
| `ikj`, `kij` | rows of B and C (stride 1) | good |
| `ijk`, `jik` | a row of A (stride 1) and a column of B (stride n) | medium |
| `jki`, `kji` | columns of A and C (stride n) | poor |
| `blocked` | `ikj` on 64×64 tiles | good, plus cache reuse |

Matrix sizes: 32, 64, 128, 250, 500, 750, 1000, 1500. With three matrices of
8-byte doubles, the working set is `3 × n² × 8` bytes, which ranges from 24 KB
(fits in L1) to about 54 MB (larger than the last-level cache of most consumer
CPUs).

### Controls

- **Compiler flags:** `-O2`, not `-O3`, because GCC's `-O3` enables loop interchange,
  which could rewrite one loop order into another and hide the effect being
  measured.
- **Sizes:** the sizes from 250 upwards are deliberately not powers of two, to
  avoid cache-set conflict misses that would confound the locality comparison.
  The three smallest sizes (32, 64, 128) are powers of two, so conflict effects
  may appear there.
- **Repetitions:** 10 rounds. In each round every (size, version) configuration runs
  once, in a freshly shuffled order, so slow drift (temperature, background
  activity) is spread evenly across configurations.
- **Warm-up:** about 2 s of untimed work before measurement starts.
- **Scheduling:** the process is pinned to one logical CPU (CPU 2) and runs at high
  priority, to reduce scheduling noise.
- **Correctness check:** every timed result is compared with a reference result.
  `max_rel_error` should be 0 for every row.
- **Recorded conditions:** CPU model, cache sizes, RAM and whether the laptop was on
  mains power are saved to `system_<machine>.txt`.

## Running it (Windows)

1. Extract the whole folder. Don't run the program from inside the zip.
2. Plug the laptop in, close other programs and set the Windows power mode to
   **Best performance**.
3. Double-click `bin\matmul_bench.exe`. If Windows SmartScreen shows "Windows
   protected your PC", click **More info → Run anyway**. The program is
   unsigned because it was built for this project.
4. Leave the computer alone until it says *Finished* (about 20–40 minutes).
5. Two files appear next to the program:
   - `results_<machine>.csv`: one row per timed run
   - `system_<machine>.txt`: hardware and settings

Optional: `matmul_bench.exe --quick` runs a 1-minute test on small sizes only.

## Building from source

Windows executable (cross-compiled on Linux, as used for this study):

```
x86_64-w64-mingw32-gcc -O2 -static -o bin/matmul_bench.exe src/matmul_bench.c -lm
```

Linux:

```
gcc -O2 -o matmul_bench src/matmul_bench.c -lm
```

Compiler used for the distributed executable: GCC 13 (MinGW-w64).

## Output format

`results_<machine>.csv` columns:

| Column | Meaning |
|---|---|
| `machine`, `cpu` | where it ran |
| `round` | repetition number (1–10) |
| `size` | n (matrix is n × n) |
| `order` | loop order / version |
| `seconds` | wall-clock time of one multiplication |
| `gflops` | 2n³ / seconds / 10⁹ |
| `max_rel_error` | largest relative difference from the reference result |

## Limitations

- Results are specific to the tested machines, compiler and flags.
- Timing measures the whole system: turbo boost, background tasks and
  temperature can all add noise. The repeated, shuffled runs reduce this noise,
  but don't remove it.
- The benchmark is single-threaded and doesn't measure multi-core effects.
- Hardware performance counters (cache-miss counts) aren't collected. The cache
  explanation is inferred from where performance changes relative to the
  published cache sizes.
