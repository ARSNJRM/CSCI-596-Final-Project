# Adaptive Sampling for Parallel 2D Ising Simulations

A **USC CSCI 596** project that uses Monte Carlo simulation to measure how
magnetic order changes with temperature. The project asks how to allocate a
fixed CPU budget across temperatures and how much time MPI and OpenMP can
save on a fixed workload.

On USC Discovery, autocorrelation-aware sampling produced **19.2% and 46.7%
lower mean squared error** than uniform sampling at the two tested budgets.
In the separate strong-scaling study, **2 MPI ranks × 4 OpenMP threads**
achieved a **6.05× speedup** over one core.

[Model](#model) · [Sampling strategies](#sampling-strategies) ·
[Strategy results](#strategy-results) · [Strong scaling](#strong-scaling) ·
[Reproduce the results](#reproduce-the-results) · [Run a new study](#run-a-new-study)

## Model

The two-dimensional Ising model puts spins on a square grid. Each spin has
one of two orientations, +1 or −1. Neighboring spins favor alignment.
Thermal fluctuations create more disorder as temperature rises. The grid
wraps at its boundaries, so every spin has four neighbors.

![Illustrative evolution of three 16-by-16 Ising lattices at low, near-transition, and high temperatures](artifacts/readme/ising_dynamics.gif)

*Blue and gold indicate the two spin orientations. The animation follows
seeded trajectories at T=1.5, 2.27, and 3.5, with 20 sweeps between frames.*
[Static frame](artifacts/readme/ising_dynamics.png) ·
[Animation generator](scripts/render_readme_assets.py)

The study measures **absolute magnetization per spin**, written `|m|`. A
fully aligned grid scores 1 and a grid with equal numbers of up and down
spins scores 0. For example, 12 up and 4 down gives `|m| = |12 − 4| / 16 = 0.5`.
We estimate its long-run average at each temperature and record energy per
spin for the reference diagnostics.

One Monte Carlo sweep visits both colors of the checkerboard grid. At each
site, the simulator proposes a flip with probability 0.5 and uses the
Metropolis rule to accept it based on the energy change and temperature.
The simulator records samples after an initial burn-in period. MPI distributes
temperature tasks across processes, and OpenMP divides same-color updates
and observable calculations among the threads within each process.

## Sampling strategies

Successive simulation samples can look alike, especially near the transition.
The variance `v` describes the size of fluctuations. The autocorrelation
factor `g` describes how much repetition those fluctuations create across
samples. With `n` recorded samples, the estimated variance of the sample
mean is approximately `v × g / n`. For example, `g = 10` means that ten
recorded sweeps provide roughly one independent sample's worth of information.

Short pilot runs estimate `v` and `g`. Separate calibration runs measure
the cost of a sweep. The controller freezes each production plan, then
starts independent production chains.

| Strategy | How it allocates production sweeps |
|---|---|
| **Uniform** | Gives every temperature the same number of sweeps. |
| **Variance** | Uses pilot variance and sweep cost to choose the count at each temperature. |
| **Aware** | Uses pilot variance, autocorrelation, and sweep cost to choose the count at each temperature. |

A short pilot can be extended when its estimates are unstable. The
diagnostics can replace an unreliable estimate with a value from a nearby
temperature if the pilot reaches its extension limit. The planner also
accounts for the slowest MPI rank, since it determines when production can
finish. [Diagnostic code](scripts/diagnostics.py) ·
[Budget allocator](scripts/allocate_budget.py) · [Study configuration](configs/step8_9.json)

## Strategy results

The strategy comparison used a **16 × 16 lattice**, nine temperatures from
1.5 to 3.5, and **2 MPI ranks × 2 OpenMP threads**. Each of the three
strategies ran five times at each nominal budget, producing 30 policy runs
and 270 temperature means.

Mean squared error (MSE) averages the squared distance between estimated
and reference magnetization over the nine temperatures. The table gives
mean MSE ± one standard error across the five repeats, in units of 10⁻⁶.

| Nominal budget (core-seconds) | Uniform | Variance | Aware |
|---:|---:|---:|---:|
| 120 | 3.534 ± 0.966 | 4.134 ± 0.996 | **2.856 ± 0.452** |
| 240 | 1.830 ± 0.585 | 1.380 ± 0.520 | **0.976 ± 0.056** |

The reference uses independent, longer chains on the same lattice and
temperature grid. Random and aligned starting states and two chain lengths
provide reference checks. The paired 95% intervals for the Aware–Uniform
MSE difference include zero at both budgets, conditional on the shared
reference. The reductions above describe the observed averages.
[Reference data](artifacts/step8_9_refined/reference.json) ·
[Reference sensitivity](artifacts/step8_9_refined/reference_sensitivity.json)

![MSE versus measured CPU cost for the three sampling strategies at two budgets](artifacts/step8_9_refined/mse_cost.png)

One core-second is one reserved CPU core for one second. Policy cost includes
calibration, applicable pilot work, production, and reporting. Both adaptive
policies are charged for the shared pilot. All 30 runs fell within the
predeclared ±15% tolerance of their nominal budgets. The full study used
11,202 core-seconds, including reference work. [Policy costs](artifacts/step8_9_refined/runs.csv) ·
[Study accounting](artifacts/step8_9_refined/study_costs.json)

![Mean absolute magnetization across nine temperatures at the 240-core-second budget](artifacts/step8_9_refined/magnetization_B240.png)

[120-core-second magnetization curve](artifacts/step8_9_refined/magnetization_B120.png) ·
[Strategy results archive](artifacts/step8_9_refined/d_refined_results.tar.gz)

### Pilot diagnostics

![Pilot autocorrelation, production sweeps by strategy, and extension and fallback counts at the two budgets](artifacts/step8_9_refined/pilot_allocation_diagnostics.png)

Autocorrelation is strongest near the transition, where Aware assigns more
sweeps than at the ends of the temperature grid. Eighteen of the 90 pilot
diagnostic records used an extension, and all 90 used direct estimates of
variance and autocorrelation in the final plan. Replaying the frozen pilots
with the recorded cost inputs reproduced all 30 archived sweep allocations.
[Diagnostic data](artifacts/step8_9_refined/pilot_allocation_diagnostics.csv) ·
[Replay record](artifacts/step8_9_refined/pilot_allocation_provenance.json)

## Strong scaling

The benchmark kept the workload fixed at **L=128**, nine temperatures, 2,000
burn-in sweeps, and 6,000 recorded sweeps per temperature. Ten MPI/OpenMP
layouts ran three times each on one Intel Xeon Silver 4116 node. Speedup is
the single-core median wall time divided by the layout's median wall time.
Parallel efficiency is speedup divided by the number of cores. The measurement
uses the slowest rank's elapsed time, including sampling and CSV writes.

| MPI ranks × OpenMP threads | Cores | Median wall time | Speedup | Efficiency |
|---|---:|---:|---:|---:|
| 1 × 1 | 1 | 21.801 s | 1.00× | 100.0% |
| 1 × 2 | 2 | 11.059 s | 1.97× | 98.6% |
| 1 × 4 | 4 | 6.013 s | 3.63× | 90.6% |
| 1 × 8 | 8 | 3.868 s | 5.64× | 70.5% |
| 2 × 1 | 2 | 12.360 s | 1.76× | 88.2% |
| 4 × 1 | 4 | 7.541 s | 2.89× | 72.3% |
| 8 × 1 | 8 | 5.674 s | 3.84× | 48.0% |
| 2 × 2 | 4 | 6.466 s | 3.37× | 84.3% |
| 2 × 4 | 8 | **3.605 s** | **6.05×** | 75.6% |
| 4 × 2 | 8 | 4.105 s | 5.31× | 66.4% |

![Runtime and speedup by CPU count for MPI, OpenMP, and hybrid layouts](artifacts/step10/strong_scaling.png)

With eight MPI ranks, the static assignment gives two temperatures to one
rank and one to each of the other ranks. That imbalance limits the speedup
available from distributing just nine tasks. The two-thread OpenMP layout
provided the highest efficiency among the parallel configurations.
[Individual timings](artifacts/step10/scaling/trials.csv) ·
[Benchmark configuration](configs/strong_scaling.json) ·
[Discovery result archive](artifacts/step10/strong_scaling.tar.gz) ·
[Benchmark source archive](artifacts/step10/benchmark_source.tar.gz)

## Reproduce the results

From the repository root, create a Python environment and run the analysis
against the archived temperature means and timing data. The script verifies
the archived tables and writes regenerated figures to a new output directory.
The recorded reproduction uses Python 3.11.9.

Bash:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce_study.py --out results/reproduction
python scripts/plot_pilot_diagnostics.py --input artifacts/step8_9_refined/pilot_allocation_diagnostics.csv --out results/reproduction/pilot_allocation_diagnostics.png
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/reproduce_study.py --out results/reproduction
.\.venv\Scripts\python.exe scripts/plot_pilot_diagnostics.py --input artifacts/step8_9_refined/pilot_allocation_diagnostics.csv --out results/reproduction/pilot_allocation_diagnostics.png
```

The outputs contain the strategy tables and figures under `strategy/recomputed/`,
the benchmark summary and figure under `scaling/`, and the verification report
in `reproduction.json`. The strategy archive records the locations of the raw
chains on Discovery. [Verified reproduction record](artifacts/step11/reproduction.json)

## Run a new study

Build the simulator with CMake 3.16 or later and a C++17 compiler. Use an MPI and
OpenMP toolchain for parallel runs. The release build targets the compilation
host's CPU, so build on the type of node where you intend to run.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ising --build-info
OMP_NUM_THREADS=1 ./build/ising --L 16 --T 2.27 --burnin 20000 --sweeps 50000 --seed 2026 --out run.csv
```

The parallel build reports `mpi=1` and `openmp=1`. The
[pilot example](configs/pilot.example.json) and [production example](configs/production.example.json)
show the temperature-grid and sampling-plan formats.

### USC Discovery

Set `CARC_ACCOUNT` to your allocation name. Review the node selection in
[the strategy configuration](configs/step8_9.json), then prepare the Python environment.

```bash
module load gcc/13.3.0 openmpi/5.0.5 python/3.11.9 cmake/3.29.4
python3 -m venv .venv-carc
source .venv-carc/bin/activate
python -m pip install -r requirements.txt
```

Run the strategy study using a new study directory, or submit the fixed-work
benchmark as a separate job.

```bash
python scripts/step8_9_study.py submit --account "${CARC_ACCOUNT:?Set your Slurm allocation}" --out results/step8_9/new-study
python scripts/step8_9_study.py status --study results/step8_9/new-study
# After the strategy study finishes:
python scripts/step8_9_study.py account --study results/step8_9/new-study

sbatch --account "${CARC_ACCOUNT:?Set your Slurm allocation}" scripts/carc_strong_scaling.sbatch
```

The study controller saves the source and sampling plans, submits the
reference and production jobs, and compiles the comparison bundle. Reference
follow-ups reuse saved production results through
[`refine_reference.py`](scripts/refine_reference.py). The
[regression suite](scripts/test_reference_comparison.py) covers reference
checks, frozen plans, recovery, archive contents, and cost accounting.
