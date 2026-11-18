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
| 4 | OpenMP intra-lattice parallelism | todo |
| 5 | MPI temperature-task distribution | todo |
| 6–9 | Pilot diagnostics, budget allocation, production, comparison | todo (Python) |
| 10 | Strong-scaling + visualization | todo |
| 11 | Reproducible pipeline wiring | partial |

The serial core is validated: MC means match exact L=4 averages within Monte
Carlo error across the full temperature grid. Run it yourself:

```bash
bash scripts/run_validation.sh
```

## Build & run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# single temperature, serial
./build/ising --L 4 --T 2.27 --burnin 20000 --sweeps 500000 --seed 2026 --out run.csv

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
- **Config schema** (`configs/pilot.example.json`): target `--config`/`--plan`
  interface for Step 5. Not yet read by the C++ core; documented so Python
  (allocator) and the MPI driver build against the same keys.

## Layout

```
include/ising/   lattice.hpp  metropolis.hpp  rng.hpp   (header-only core)
src/             ising_main.cpp                         (CLI runner)
scripts/         exact_enumeration.py  validate_serial.py  run_validation.sh
configs/         pilot.example.json                     (frozen config schema)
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

## Next step

Implement **Step 4 (OpenMP)** inside `Metropolis::update_color`: parallelize the
loop over one color's sites with `#pragma omp parallel for`, give each thread its
own `Rng(master_seed, task_id, omp_get_thread_num())`, keep the barrier between
colors. Then re-run `scripts/run_validation.sh` — the pass/fail check must still
pass (statistical agreement, not bit-identical trajectories).
