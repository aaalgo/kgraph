# SIFT1M graph construction benchmark

## Release comparison · December 28, 2026

The releases before and after Boost removal achieved nearly identical Recall@100
on both profiles. Their construction time ranges overlapped. On Medium, the
bug-fix build reached **99.160% Recall@100** and took **43.88 s**, compared
with **98.957%** and **40.85 s** after Boost removal.

| Release build | Meaning | Executable | SHA256 prefix |
| --- | --- | --- | --- |
| `pre` | Before removing Boost dependencies (`7cce984`) | `releases/pre/index` | `361bbd66cd87` |
| `post` | After removing Boost dependencies, before the bug fix | `releases/post/index` | `35f524a04b25` |
| `current` | After the top-K update counting fix ([`6e9b216fd9`](https://github.com/aaalgo/kgraph/commit/6e9b216fd9c4de7428f471e017f134a11b378730)) | `./index` | `e68a0f5d242a` |

The fix uses the reverse insertion's own rank when counting top-K updates.
The release labels describe the tested binaries. The local executable reports
an unknown version, and the working tree also contains changes to random
sampling. The measurements alone cannot isolate the effect of the fix.

### Construction results

The 18 SIFT1M builds ran on a system with an Intel Core i9-13900K and
64 GiB DDR5 memory, using all 32 hardware threads. Each row summarizes three runs. Values are medians except for the
time range. Recall@100 uses the same 10,000 independently evaluated vertices
throughout. Cost is the percentage of all unordered vector pairs represented
by the logged distance comparison count.

| Profile | Build | Time (s) | Range (s) | Recall@100 | Iterations | Cost | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | `pre` | 21.12 | 20.95–21.26 | 93.716% | 9 | 0.703% | 3.57 |
| Fast | `post` | 21.18 | 21.08–21.35 | 93.711% | 9 | 0.703% | 3.57 |
| Fast | `current` | 18.55 | 17.88–21.39 | 89.380% | 8 | 0.538% | 3.45 |
| Medium | `pre` | 42.04 | 39.85–42.09 | 98.950% | 9 | 1.633% | 5.07 |
| Medium | `post` | 40.85 | 40.37–41.20 | 98.957% | 9 | 1.633% | 5.07 |
| Medium | `current` | 43.88 | 42.82–44.67 | 99.160% | 9 | 1.798% | 5.11 |

**Fast.** In two of three runs, `current` stopped at iteration eight when
the internal control estimate crossed 90%. Independent recall was 89.380%
and 89.338%. The nine-iteration run took 21.39 s and reached 93.929%.
The shorter median time therefore does not establish a speedup at equal recall.

**Medium.** All nine builds stopped after nine iterations. Compared with
`post`, `current` gained 0.203 percentage points of recall, performed 10.1%
more distance comparisons and took 7.4% longer. Only `current` reached
99% independent recall in all three runs.

**Slow** has not been measured. The local result directories for Fast and
Medium are `results/20261229T014430.092396Z` and `results/20261229T014952.157634Z`,
respectively. The separate validation run and synthetic tests are excluded.

## Running the benchmark

Run from the repository root on Linux with Python 3.11+, NumPy, h5py,
Matplotlib, GNU time at `/usr/bin/time`, and g++ with OpenMP.
The runner uses the existing executables without rebuilding them.

```sh
python benchmark/run.py --smoke
python benchmark/run.py
```

To run just Fast across all three binaries (nine builds), use
`python benchmark/run.py --profile fast`. The same option accepts `medium` or `slow`.

The smoke test uses 2,000 synthetic vectors, checks 100 exact rows against
NumPy, then runs each binary once per profile and generates the reports.
Its timings are only for testing the pipeline.

The full run downloads the [ANN-Benchmarks SIFT file](https://ann-benchmarks.com/sift-128-euclidean.hdf5),
converts only the million 128-dimensional base vectors to float32 LSHKIT
format, and builds the exact sample. To prepare the cache separately, run
`python benchmark/prepare.py`. Allow about 4 GiB of free disk for the cache
and one temporary graph. Avoid simultaneous runs on the same machine.

## Protocol

Run `releases/pre/index`, `releases/post/index`, and `./index` sequentially.
Each profile has three repetitions, rotating which binary goes first.
OpenMP uses all logical CPUs in the process affinity mask with dynamic teams
disabled and threads bound to hardware threads. There are 27 builds in total.

| Profile | L | S | R | Target recall | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast | 100 | 10 | 50 | 0.9 | 0.01 |
| medium | 150 | 15 | 100 | 0.99 | 0.001 |
| slow | 200 | 20 | 200 | 0.999 | 0.0001 |

All use K=100, 30 iterations maximum, 100 controls, seed 1998, no reverse
completion and no pruning. The internal controls drive early stopping.
Construction seconds come from each executable's wall timer around build,
including control generation and excluding data load and graph save.
Peak RSS covers the entire executable. Cost is the logged cumulative
distance comparison count divided by N(N-1)/2.

The independent sample has 10,000 distinct base rows drawn with seed 2026
after excluding the control sets of both release implementations on this
GNU toolchain. Exact squared Euclidean distances use integer arithmetic on
the original byte-valued descriptors. Self matches are excluded and smaller
IDs win exact distance ties. Recall@100 is the mean fraction of exact IDs
in the first 100 saved neighbors, with no extra credit for other tied IDs.
The evaluator expects the version 2 default graph format with L neighbors
and 12-byte records. Each temporary graph is removed after evaluation.

## Results and baseline reuse

Each invocation creates a UTC timestamped directory in `benchmark/results/`.
Keep the full run directory for future comparisons. The manifest identifies
executables by SHA256 and records dataset, exact sample, CPU and settings.
Raw logs, peak memory files, `results.csv` and `iterations.csv` retain the
individual measurements. `summary.csv` reports median time, range, median
Recall@100, and the ratio of pre median time to each other median time.
Check achieved recall alongside speedup because stopping iterations can differ.

- `time.png` shows median times and ranges.
- `recall.png` plots independent Recall@100 against time.
- `convergence.png` shows internal control estimates for each repetition.

To rerun only the current binary and reuse archived measurements, substitute
the printed directories below.

```sh
python benchmark/run.py --binary ./index
python benchmark/report.py benchmark/results/NEW --baseline benchmark/results/FULL
```

The combined report goes under `NEW/comparison/`. The report checks the data,
truth, profile and OpenMP settings. Use the same hardware and comparable system
load. Omit `--baseline` to regenerate a single run's report.
