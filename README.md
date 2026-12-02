# Adaptive Sampling for Parallel 2D Ising Simulations

CSCI 596 final project. We are building a parallel Monte Carlo simulation of
the 2D Ising model and studying how to divide a fixed computing budget across
different temperatures to estimate magnetization more accurately.

## Background

The Ising model represents a magnetic material as a grid of spins, each
pointing up or down. Neighboring spins interact, and changing the temperature
changes how ordered the system is.

A simulation produces a sequence of samples, but nearby samples are not
independent. Near the phase transition, this correlation can persist for many
steps. Running the same number of steps at every temperature can therefore
leave some temperatures with much less useful information than others.

## Approach

We use checkerboard Metropolis updates on a square lattice with periodic
boundaries. MPI distributes separate temperature simulations across processes,
and OpenMP parallelizes spin updates within each simulation. Python scripts
handle sampling diagnostics, budget allocation, and analysis.

Before the main run, a short pilot estimates the variance, autocorrelation,
and computational cost at each temperature. We compare three ways of
allocating the sampling budget:

- **Uniform:** give every temperature the same number of sampling steps.
- **Variance only:** allocate using the estimated variance and cost.
- **Autocorrelation aware:** also account for how strongly successive samples
  are correlated.

The idea is to spend more computation where it contributes most to reducing
estimation error. The update rule stays the same; the number of sampling
steps assigned to each temperature changes.

## Experiments

We plan to compare the three strategies over repeated runs and different
computing budgets. The main outputs will be magnetization curves, mean squared
error against an independent reference for the same lattice size, and parallel
scaling measurements.

We expect autocorrelation-aware allocation to improve accuracy per unit of
computation, particularly around the phase transition. Whether that gain
outweighs the extra pilot and analysis work is what the experiments will test.
Comparisons will include those overheads and the cost of reserved CPU cores,
including time when some ranks are idle.

## Current progress

Steps 8-9 are implemented and have been run on USC Discovery with L=16, nine
temperatures, two MPI ranks and two OpenMP threads per rank. The comparison
uses two nominal budgets (120 and 240 core-seconds), five independent repeats
per budget and an independent same-size reference checked with hot/cold starts
and doubled chain length. All 30 policy runs met the predeclared 15% cost
tolerance, including pilot, diagnostics, idle allocated cores and reporting.

Mean MSE +/- standard error across five repeats, in units of 1e-6:

| Nominal budget (core-s) | uniform | variance | aware |
| ---: | ---: | ---: | ---: |
| 120 | 3.758 +/- 0.769 | 4.209 +/- 1.178 | 2.937 +/- 0.787 |
| 240 | 2.145 +/- 0.465 | 1.530 +/- 0.663 | 0.967 +/- 0.267 |

The observed aware MSE is about 22% and 55% below uniform at the two budgets.
These estimates are conditional on the shared finite-precision reference;
its mean squared standard error is 2.26e-7. Error bars are between-repeat
standard errors, not 95% confidence intervals. Budget levels reuse seeds for
the same repeat/strategy and are correlated. All samples were retained; 25 of
270 chain-level uncertainty estimates failed the blocking plateau heuristic
and are flagged in the detailed data. No universal strategy ranking is claimed.

[Results and data](artifacts/step8_9/) include the
[MSE-versus-cost figure](artifacts/step8_9/mse_cost.png), magnetization figures,
per-repeat measurements and full cost summaries. The physical study consumed
6360 core-seconds, including the reference and final aggregation. Broader
parallel correctness checks and strong-scaling measurements remain separate
work; no scaling result is claimed here.

The Step 8-9 entry point on Discovery is:

```bash
module load gcc/13.3.0 openmpi/5.0.5 python/3.11.9 cmake/3.29.4
python3 -m venv .venv-carc
source .venv-carc/bin/activate
python -m pip install -r requirements.txt
python scripts/step8_9_study.py submit --account <allocation> --out results/step8_9/<new-study>
python scripts/step8_9_study.py status --study results/step8_9/<new-study>
```

It freezes the code/config, submits the checked reference and repeated runs
with dependencies and queue throttling, and generates the comparison bundle.
The study uses the node recorded in `configs/step8_9.json`; adjust it for a
different cluster before submitting. Interrupted submission can be continued
with `resume --study <study-directory> --account <allocation>`. After the final
job completes, `account --study <study-directory>` records the final resource
total and updates `step8_9_results.tar.gz` in that study directory.

## Build and run

The simulator needs a C++17 compiler and CMake 3.16 or later. Install MPI and
OpenMP support for parallel runs. The Python diagnostics and checks use NumPy;
plotting uses Matplotlib.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ising --build-info
```

CMake permits a single-process or single-thread fallback if MPI or OpenMP is
missing. Check that `--build-info` reports `mpi=1 openmp=1` (in either order)
before running parallel experiments. Release builds use `-march=native`, so
build on the same CPU type used for execution.

For a single-temperature run:

```bash
./build/ising --L 32 --T 2.27 --burnin 20000 --sweeps 50000 --seed 2026 --out run.csv
```

For a pilot over the temperatures in the example configuration:

```bash
OMP_NUM_THREADS=4 mpirun -np 4 ./build/ising --config configs/pilot.example.json
```

To run a sampling plan produced by the allocator:

```bash
OMP_NUM_THREADS=4 mpirun -np 4 ./build/ising --plan configs/production.example.json
```

The last command uses an example plan. Generated plans use the same format.
On Discovery, run simulations inside a Slurm allocation. The Step 8-9 entry
point above submits the included Slurm scripts automatically.

For the MPI/OpenMP checks on a machine with both toolchains available:

```bash
python3 scripts/check_hybrid.py
```

## Repository layout

- `include/ising/` contains the lattice, updates, random number generation,
  configuration parser, and parallel runner.
- `src/` contains the simulation entry points.
- `scripts/` contains diagnostics, budget allocation, checks, experiment
  orchestration, and analysis.
- `configs/` contains example simulation and experiment configurations.
- `artifacts/step8_9/` contains the completed strategy comparison and its data.
- `results/` holds generated output and is excluded from version control.
