# Autocorrelation-Aware Adaptive Sampling for Parallel 2D Ising Simulations

CSCI 596 final project. Hybrid MPI + OpenMP simulation of the 2D Ising model,
with a pilot-driven sampling budget that spends more compute where samples are
least informative (high variance × high autocorrelation), then tests whether
that beats uniform allocation at equal cost.

## Status

| Step | What | State |
|------|------|-------|
| 1 | Lattice, periodic boundaries, observables | **done** (`include/ising/lattice.hpp`) |
| 2 | Serial checkerboard Metropolis, lazy proposal q=0.5 | **done** (`include/ising/metropolis.hpp`) |
| 3 | Burn-in + production runner, L=4 exact-enumeration validation | **done** (`src/ising_main.cpp`, `scripts/`) |
| 4 | OpenMP intra-lattice parallelism | implemented (`parallel_runner.hpp`); multi-thread runtime check pending |
| 5 | MPI temperature-task distribution | implemented (`hybrid_main.cpp`); multi-rank runtime check pending |
| 6–9 | Pilot diagnostics, budget allocation, production, comparison | todo (Python) |
| 10 | Strong-scaling + visualization | todo |
| 11 | Reproducible pipeline wiring | partial |

The serial core can be checked against exact L=4 averages with:

```bash
bash scripts/run_validation.sh
```

## Build & run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# single temperature, serial
./build/ising --L 4 --T 2.27 --burnin 20000 --sweeps 500000 --seed 2026 --out run.csv

# nine-temperature MPI/OpenMP pilot (requires MPI and OpenMP installed)
OMP_NUM_THREADS=4 mpirun -np 4 ./build/ising --config configs/pilot.example.json

# frozen production plan; each temperature may have its own sweep count
OMP_NUM_THREADS=4 mpirun -np 4 ./build/ising --plan configs/production.example.json

# Step 4/5 acceptance on a machine with MPI + OpenMP
python3 scripts/check_hybrid.py

# exact reference (L=4 only)
python3 scripts/exact_enumeration.py --L 4 --grid
```

`ising` flags: `--L --T --burnin --sweeps --seed --task-id --chain-id --init {up|rand} --out`.

## Frozen interfaces (agree before diverging — do not change silently)

These are the contracts that let the four workstreams proceed in parallel. If
one must change, change it in one PR and tell everyone.

- **Physics conventions** (`lattice.hpp`): `J = k_B = 1`, zero field; `idx = y*L + x`;
  `H = -Σ_{x,y} s(x,y)·(s(x+1,y)+s(x,y+1))` with PBC; aligned state ⇒ `H = -2N`.
- **Update rule** (`metropolis.hpp`): checkerboard, color `(x+y)%2`, color 0 then 1;
  lazy proposal probability `q = 0.5`, identical everywhere; one sweep = one
  update opportunity per site; `dE ∈ {-8,-4,0,4,8}`.
- **RNG** (`rng.hpp`): `mt19937_64` seeded by `derive_seed(master_seed, task_id, thread_id)`
  via splitmix64. Every stream is reproducible from those three ints + the
  engine name. **Step 4 rule:** each OpenMP thread gets its own `Rng` with its
  own `thread_id`; never share a mutable engine.
- **Runner output CSV**: `T,chain_id,sweep,abs_m,e` with `abs_m = |M|/N`, `e = H/N`.
- **Config schema**: `--config` reads `configs/pilot.example.json` with a
  top-level `pilot_sweeps`; `--plan` reads the same common fields with a
  top-level `production_sweeps` or per-temperature `sweeps` overrides (see
  `configs/production.example.json`). Temperature IDs must be unique integers.
  The driver assigns `temperature_id % rank_count`, saves each full chain as
  `T_id_<id>.csv`, and writes `summary.csv` plus `run_metadata.txt` to
  `output_dir`. The summary keeps temperature IDs separate and reports the
  maximum rank wall time. Its means are descriptive; final uncertainty
  analysis belongs to Steps 6–9.
- **Thread/MPI behavior**: one persistent OpenMP region per complete chain;
  a thread-private `mt19937_64` stream uses `(master_seed, temperature_id,
  thread_id)`. Implicit `omp for` barriers separate colors, and 64-bit
  reductions finish before one thread records each sweep. MPI requests
  `MPI_THREAD_FUNNELED`; only the main thread calls MPI. One rank owns each
  whole temperature chain, with no spatial domain decomposition.

## Layout

```
include/ising/   lattice.hpp  metropolis.hpp  rng.hpp  parallel_runner.hpp  config.hpp
src/             hybrid_main.cpp  ising_main.cpp         (hybrid runner; original serial baseline)
scripts/         exact_enumeration.py  validate_serial.py  run_validation.sh  check_hybrid.py
configs/         pilot.example.json  production.example.json
```

## Team mapping (from the outline)

- **A — model & correctness** owns `lattice.hpp`, `metropolis.hpp`, exact
  enumeration, reference curves.
- **B — MPI+OpenMP & performance** owns Step 4/5 (OpenMP in `metropolis.hpp`
  sweep, MPI driver) and the strong-scaling study.
- **C — diagnostics & budget** owns Python variance/autocorrelation (`g`), cost,
  and the three allocators.
- **D — production & analysis** wires the pipeline, runs the three-strategy
  comparison, and makes the magnetization / MSE-vs-cost figures.

## Validation note

The single-thread hybrid runner matches the original serial baseline byte for
byte for the same seed and parameters. MPI/OpenMP builds and 2/4/8-thread,
multi-rank statistical checks must be run on a machine with both toolchains.
The original fixed-seed `run_validation.sh` can fail its 3-sigma criterion at
T=2.27 with 500,000 sweeps; a longer 2,000,000-sweep check passed locally.
