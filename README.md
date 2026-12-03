# Adaptive Sampling for Parallel 2D Ising Simulations

A scientific computing project for **USC CSCI 596**, combining Monte Carlo
simulation, MPI/OpenMP parallelism, and adaptive allocation of computing resources.
The project measures magnetic order across temperature and compares three ways
to distribute a fixed computing budget: uniform sampling, variance-based
sampling, and autocorrelation-aware sampling.

The central question is **how much estimation accuracy each strategy achieves
per unit of allocated CPU time**, including the work required to choose its
sampling plan.

**Current milestone:** production sampling and repeated strategy comparison
(Steps 8-9) are complete for an L=16 study on USC Discovery. The next milestones
are systematic upstream validation, strong-scaling measurements, and final
pipeline integration.

[Model](#model-and-observables) · [Sampling](#sampling-and-budget-allocation) ·
[Results](#results) · [Reproduce the analysis](#reproduce-the-saved-comparison) ·
[Build and run](#build-and-run) · [Project status](#project-status)

## Model and observables

The two-dimensional Ising model represents a magnetic material as a square
lattice. Each lattice site contains a spin with one of two values, +1 or -1,
representing two possible orientations. Neighboring spins favor alignment;
temperature controls the strength of thermal fluctuations. Low temperatures
favor large aligned regions, while higher temperatures produce more disorder.

![Illustrative evolution of 16-by-16 Ising lattices at low, near-transition, and high temperatures. Blue and gold represent the two spin orientations.](artifacts/readme/ising_dynamics.gif)

*Seeded illustrative trajectories from random initial states at T=1.5, 2.27,
and 3.5. Each frame advances 20 Monte Carlo sweeps. The label |m| shows the
instantaneous absolute magnetization. [Static frame](artifacts/readme/ising_dynamics.png)
and [asset generator](scripts/render_readme_assets.py).*

The lattice has periodic boundaries: its left and right edges connect, as do
its top and bottom edges. Every spin therefore has four nearest neighbors.
An L=16 lattice contains 16 × 16 = 256 spins. The neighbor coupling J and
Boltzmann constant k_B are set to one, with zero external field. Temperature
is expressed in model units relative to the interaction strength.

The main observable is **absolute magnetization per spin**, |m|. It measures
the imbalance between the two spin populations:

$$
|m| = \frac{1}{L^2}\left|\sum_i s_i\right|.
$$

A fully aligned lattice has |m|=1. Equal populations have |m|=0. For example,
12 positive and 4 negative spins give |m|=8/16=0.5. The study estimates the
long-run average of this quantity at each temperature. Energy per spin is
recorded alongside magnetization and used in reference diagnostics.

The simulator uses lazy checkerboard Metropolis updates with proposal
probability q=0.5. A sweep visits both checkerboard colors. Each proposed spin
flip is accepted according to its energy change and temperature. Spins of one
color are updated together, followed by the other color. Initial burn-in
sweeps precede the samples used for estimation.

## Sampling and budget allocation

Successive Monte Carlo samples are correlated. Taking many snapshots of a
slowly changing system can add less information than the sample count alone
suggests. This effect is especially relevant near the transition between
ordered and disordered states.

The controller combines a short **pilot run** with a separate cost calibration
to estimate three quantities at each temperature:

| Quantity | Meaning | Role in allocation |
|---|---|---|
| Variance, v | How widely the observable fluctuates | Estimates the scale of sampling uncertainty |
| Autocorrelation factor, g | How strongly successive observations remain related | Adjusts the information gained from each sample |
| Cost per sweep, c | Measured computation time at that temperature | Converts available resources into sample counts |

For an equilibrated chain, a useful approximation is
`Var(sample mean) ≈ v × g / n`, where n is the sample count. The corresponding
effective sample count is approximately n/g. For example, g=10 gives roughly
one independent sample's worth of information per ten recorded samples.

The experiment compares the following policies:

| Policy | Allocation rule | Information used |
|---|---|---|
| **Uniform** | Equal production sweep counts across temperatures | Calibrated costs and the available budget |
| **Variance** | Minimize a variance-based error surrogate subject to cost and sample bounds | Pilot variance and calibrated costs |
| **Aware** | Include autocorrelation in the error surrogate | Pilot variance, autocorrelation, and calibrated costs |

Adaptive planning uses the allocator in `scripts/allocate_budget.py`. The
experiment controller then checks a static-rank runtime model: the slowest MPI
rank determines production wall time. Plans include per-temperature sample
counts, independent seeds, and output locations, and are frozen before
production. Pilot extensions and configured fallback rules handle incomplete
diagnostics.

## Parallel execution and workflow

MPI distributes **temperature tasks** across processes. A task belongs to the
rank identified by `temperature_id % number_of_ranks`. Within each task,
OpenMP parallelizes updates of a checkerboard color and reductions for the
observables. This separates parallelism across temperatures from parallelism
within a lattice.

An MPI process is an independent worker handling its assigned temperatures.
OpenMP threads are workers inside that process, sharing the lattice as they
update its sites. A 2-rank × 2-thread run therefore uses four CPU cores.

```mermaid
flowchart LR
    C["Lattice, temperature grid<br/>and computing budget"] --> K["Cost calibration"]
    K --> U["Uniform plan"]
    K --> P["Pilot diagnostics"]
    P --> V["Variance plan"]
    P --> A["Aware plan"]
    U --> R["MPI + OpenMP<br/>production sampling"]
    V --> R
    A --> R
    R --> E["MSE, uncertainty<br/>and full cost accounting"]
    F["Independent finite-lattice<br/>reference"] --> E
```

Each repetition calibrates costs, generates the adaptive pilot diagnostics,
freezes the three production plans, and executes them in a seeded randomized
order. Sampling and reporting use separate Slurm allocations. A final job
reconciles resource costs and aggregates the repeated comparisons.

## Completed production study

| Setting | Recorded design |
|---|---|
| System | USC Discovery, Slurm `debug` partition |
| Lattice | L=16; 256 spins with periodic boundaries |
| Temperatures | 1.5, 1.9, 2.1, 2.2, 2.27, 2.35, 2.5, 2.9, 3.5 |
| Parallel layout | 2 MPI ranks × 2 OpenMP threads; 4 allocated CPU cores |
| Nominal policy budgets | 120 and 240 core-seconds per repetition |
| Cost tolerance | ±15% of the nominal policy budget |
| Repetitions | 5 per budget, with repeat IDs 101-105 |
| Production records | 30 policy runs; 270 temperature means |
| Primary error measure | Mean squared error of mean absolute magnetization across the 9 temperatures |

Repetitions within each budget use distinct production random streams.
Matching repeat/strategy pairs reuse their seeds across budget levels, creating
dependence between the two budget groups. The reported standard errors describe
variation among repetitions within a budget.

## Results

Mean squared error (MSE) averages the squared difference between a policy's
estimated magnetization and an independent reference at each temperature.
Lower values indicate closer agreement with the reference.

The following results use the completed reference follow-up. Entries are mean
MSE ± one between-repeat standard error, in units of **10⁻⁶**.

| Nominal budget (core-s) | Uniform | Variance | Aware |
|---:|---:|---:|---:|
| 120 | 3.534 ± 0.966 | 4.134 ± 0.996 | 2.856 ± 0.452 |
| 240 | 1.830 ± 0.585 | 1.380 ± 0.520 | 0.976 ± 0.056 |

Aware has an observed mean MSE reduction of **19.2%** at budget 120 and
**46.7%** at budget 240 relative to uniform. Its mean measured cost is also
slightly lower at both budgets.

![MSE versus reconciled policy core-seconds for uniform, variance, and aware sampling at two budget levels. Error bars show one between-repeat standard error.](artifacts/step8_9_refined/mse_cost.png)

*The horizontal axis uses measured policy costs. Vertical and horizontal error
bars show one between-repeat standard error, conditional on the shared reference.*

![Average absolute magnetization across nine temperatures at nominal budget 240, with the three strategies and the independent reference.](artifacts/step8_9_refined/magnetization_B240.png)

*Average magnetization follows the transition from aligned to disordered
states. The MSE comparison quantifies the smaller differences between the
estimated curves. The budget-120 curve is available in the [result directory](artifacts/step8_9_refined/).*

### Reference and uncertainty

Reference chains use the same finite lattice and temperature grid as
production, with independent seeds, random and fully aligned starts, and two
chain lengths. The completed follow-up uses four chains at each length:

| Temperature group | Sweeps per chain at the two lengths |
|---|---|
| T=1.5, 1.9, 2.1, 2.5, 2.9 | 1 million and 2 million |
| T=2.2, 2.27, 2.35 | 2 million and 8 million |
| T=3.5 | 4 million and 8 million |

The follow-up was planned after the original reference sensitivity analysis.
Its first report flagged the T=3.5 energy blocking diagnostic. One fixed,
independent batch completed that endpoint's checks with the original
thresholds. The archive retains the initial candidate and its diagnostics.

The new reference's short-chain and random/aligned-start subgroups all give
lower mean aware MSE than uniform. Conditional paired 95% t intervals for the
aware-minus-uniform MSE difference span zero at both budgets. The study reports
the observed reductions as descriptive estimates from five repetitions.

The precision diagnostic compares the estimated shared-reference contribution
to the paired difference against half its between-repeat standard error. The
ratios are 0.503 and 0.524 for aware, against a criterion of at most 0.5. The
metadata therefore records `reference_precision_sufficient=False` for these
two comparisons. The mean squared reference standard error is 9.48 × 10⁻⁸.

Chain-level blocking diagnostics flag 25 of the 270 production uncertainty
estimates. All 270 temperature means contribute to the comparison, and the
flags accompany the detailed data. [Reference sensitivity](artifacts/step8_9_refined/reference_sensitivity.json)
contains the full set of reference views, including the original comparison.

### Cost accounting and provenance

A core-second represents one allocated CPU core for one second. Reserving four
cores for 60 seconds costs 240 core-seconds, including intervals when a rank
is idle. Policy accounting includes calibration, the applicable pilot and
diagnostic work, planning, production, validation, and common setup/reporting
overheads. A physically shared adaptive pilot is charged in full to each
adaptive policy for the comparison.
Per-policy costs assign shared overhead to each policy; physical study totals
count each allocation once.

| Nominal budget | Uniform mean cost | Variance mean cost | Aware mean cost |
|---:|---:|---:|---:|
| 120 | 129.68 | 127.88 | 127.16 |
| 240 | 262.89 | 261.65 | 258.99 |

All 30 measured policy costs satisfy the predeclared ±15% tolerance. Total
physical study cost is **11,202 core-seconds**: 6,360 for the original study and
4,842 for the follow-up, including the initial diagnostic attempt. Reference
computations are recorded separately from the policy budgets.

[Results and data](artifacts/step8_9_refined/) include per-run measurements,
reference diagnostics, plots, [verification results](artifacts/step8_9_refined/verification.json),
and the [complete compact archive](artifacts/step8_9_refined/d_refined_results.tar.gz).
The archive preserves frozen source, configurations, plans, cached statistics,
software versions, cost ledgers, and Slurm records. Local verification
reproduced the cached-data MSEs and aggregate statistics and reconciled the
saved accounting. Raw chains remain on CARC at the locations recorded inside
the archive. The [original results](artifacts/step8_9/) are retained alongside
the reference follow-up.

## Reproduce the saved comparison

The compact archive supports reanalysis of the cached temperature statistics
on a machine with Python, NumPy, and Matplotlib. Run these commands from the
repository root in a Bash-compatible shell, using a new output directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p results/review/original_study
tar -xzf artifacts/step8_9_refined/d_refined_results.tar.gz -C results/review
tar -xzf results/review/original_study.tar.gz -C results/review/original_study
python scripts/compare_strategies.py \
  --reference results/review/composite_reference.json \
  --sensitivity-reference original=results/review/original_study/reference.json \
  --out results/review/recomputed \
  results/review/original_study/runs/B*_rep*
```

The output contains the six summary rows, per-run MSEs, reference sensitivity
diagnostics, and regenerated figures. Original plan bytes and hashes are
preserved during local reanalysis.

## Build and run

The simulator requires a C++17 compiler and CMake 3.16 or later. MPI and OpenMP
enable the parallel execution modes. Python dependencies are listed in
`requirements.txt`; the recorded experiment used Python 3.11.9.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ising --build-info
```

`--build-info` reports the compiled features. Parallel experiments use
`mpi=1` and `openmp=1`. CMake also supports single-process and single-thread
fallback builds. Release compilation uses `-march=native`, so the executable
should be built for the CPU type used for execution.

Run a single temperature:

```bash
./build/ising --L 16 --T 2.27 --burnin 20000 --sweeps 50000 --seed 2026 --out run.csv
```

Run a pilot or execute an example production plan:

```bash
OMP_NUM_THREADS=4 mpirun -np 4 ./build/ising --config configs/pilot.example.json
OMP_NUM_THREADS=4 mpirun -np 4 ./build/ising --plan configs/production.example.json
```

The example configurations demonstrate the input formats. The study controller
generates budget-specific production plans. On Discovery, simulations execute
inside Slurm allocations.

### Submit a new Discovery study

```bash
module load gcc/13.3.0 openmpi/5.0.5 python/3.11.9 cmake/3.29.4
python3 -m venv .venv-carc
source .venv-carc/bin/activate
python -m pip install -r requirements.txt
python scripts/step8_9_study.py submit --account <allocation> --out results/step8_9/<new-study>
python scripts/step8_9_study.py status --study results/step8_9/<new-study>
```

The controller freezes the source and configuration, submits the independent
reference and repeated production jobs with dependencies and queue throttling,
and generates the comparison bundle. `configs/step8_9.json` contains the
temperature grid, budgets, repeat IDs, sampling bounds, and node selection.
Adapt the account and node settings to the target allocation.

Use `resume --study <directory> --account <allocation>` after an interrupted
submission. After the final job completes, `account --study <directory>`
records its resource cost and refreshes `step8_9_results.tar.gz`.

Reference follow-ups reuse completed production runs:

```bash
python scripts/refine_reference.py submit \
  --study results/step8_9/<completed-study> \
  --out results/step8_9/<new-reference-study> --account <allocation>
python scripts/refine_reference.py status --out results/step8_9/<new-reference-study>
```

`configs/reference_refinement.json` defines the fixed longer-reference design.
The `repair` action supports one targeted independent batch for failed
reference endpoints, with its configuration in `configs/reference_repair.json`.
Each follow-up submits sampling, reporting, and final comparison jobs. After
completion, `account --out <directory>` finalizes costs and updates the archive.

### Validation and README assets

Run the D reference/comparison regression checks:

```bash
python -m unittest discover -s scripts -p test_reference_comparison.py -v
```

Set `D_TEST_BINARY` to a compiled simulator path to include the reference
sampling/reporting integration check. The suite covers reference acceptance,
seed separation, fixed plans, failure recovery, archival provenance, and
cost accounting. Upstream MPI/OpenMP checks are available through
`python scripts/check_hybrid.py` on a machine with both toolchains.

Regenerate the illustrative animation:

```bash
python scripts/render_readme_assets.py
```

The generator uses the model's checkerboard update rule and fixed NumPy random
seeds to render the explanatory trajectories. Benchmark figures are generated
from the archived experiment statistics.

## Project status

| Steps | Component | Status |
|---|---|---|
| 1-3 | Lattice, serial updates, observables, small-lattice validation | Implemented with existing validation tools; systematic upstream review scheduled |
| 4-5 | OpenMP and MPI execution | Implemented; 2-rank × 2-thread Discovery integration exercised |
| 6-7 | Pilot diagnostics and budget allocation | Implemented and integrated into the production study |
| 8-9 | Production sampling and strategy comparison | Completed, including reference follow-up, cost reconciliation, and archived results |
| 10 | Strong scaling and visualization | Scaling experiments scheduled; study figures and explanatory visuals available |
| 11 | Reproducible pipeline integration | Study orchestration and archives implemented; final project integration scheduled |

Strong scaling measures how runtime changes when the same amount of work is
assigned to more CPU cores. Upcoming work combines these measurements with the
systematic upstream review and final project packaging.

## Repository layout

| Path | Contents |
|---|---|
| `include/ising/` | Lattice, updates, random streams, configuration parsing, and parallel runner |
| `src/` | Simulation entry points |
| `scripts/` | Diagnostics, allocation, experiment orchestration, analysis, validation, and asset generation |
| `configs/` | Example inputs and recorded study designs |
| `artifacts/readme/` | Illustrative animation and static frame |
| `artifacts/step8_9/` | Original production comparison |
| `artifacts/step8_9_refined/` | Reference follow-up, verified results, and full compact archive |
| `results/` | Generated local outputs, excluded from version control |
