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
| 6–7 | Pilot diagnostics, extension/fallback, budget allocation | **implemented, local acceptance passed** (1 rank × 1 thread, `scripts/acceptance_small.py`); integration with D's production/analysis **pending**; g/allocation diagnostic figures deferred to Step 10 |
| 8–9 | Production sampling, strategy comparison | todo (D) |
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

## Step 6–7 interface

Frozen contract for pilot diagnostics (`scripts/diagnostics.py`) and budget
allocation (`scripts/allocate_budget.py`). Later code and Workstream D follow
it. Python dependency: NumPy only.

### Directories

| What | Path |
|------|------|
| Pilot attempt `a` of replicate `k` (never overwritten) | `results/pilot/rep_<k>/run_<a>/` (`run_001`, `run_002`, …) |
| Diagnostics table | `results/pilot/rep_<k>/pilot_diagnostics.csv` (this exact name; there is no `diagnostics.csv`) |
| Diagnostics thresholds used | `results/pilot/rep_<k>/pilot_diagnostics_config.json` (copy of the config below) |
| Per-attempt ledger | `results/pilot/rep_<k>/pilot_attempts.csv` (seed, length, reason, `task_seconds`, core-seconds, `max_rank_seconds` per attempt × temperature) |
| Plans for replicate `k` | `results/plans/rep_<k>/` |
| Production output | `results/production/rep_<k>/<strategy>/`, set as each plan's `output_dir` |

The pilot is rerun for every replicate (Step 9), so pilot attempts,
diagnostics and plans are all keyed by `rep_<k>`. `rep_000` is development
data: `results/pilot/rep_000/run_001` is the Step 0 pilot, run with the
example config's `master_seed = 2026` rather than the derived seed rule
below; it is not part of the comparison.

Each pilot run directory holds the config copy that was run
(`pilot_config.json`), the runner outputs (`T_id_<id>.csv`, `summary.csv`,
`run_metadata.txt`), and `run_info.txt` (attempt id, seed, command, git commit,
build info, compiler, hardware, wall time). `threads_per_rank=` in
`run_metadata.txt` is the authoritative thread count for cost estimation.

### `results/pilot/rep_<k>/pilot_diagnostics.csv` (one row per temperature)

The observable is `abs_m` from the runner CSV.

| Column | Meaning |
|---|---|
| `temperature_id`, `T` | identifiers |
| `attempt_id`, `n_pilot` | pilot attempt whose series is used (the last complete one); number of samples actually read |
| `v_raw`, `v` | raw sample variance; variance actually used after fallback |
| `g_ips`, `g_sokal` | raw results of both estimators; IPS is primary |
| `ips_lag`, `sokal_window` | last lag used by IPS; Sokal window `W`; empty and flagged when no truncation was found |
| `g_raw`, `g` | primary raw estimate (`g_ips`); value actually used (clipped to ≥ 1 and/or filled by fallback) |
| `c`, `cost_method` | cost per sweep in core-seconds; `approx_task_seconds` or `measured` |
| `pilot_cost` | core-seconds of **all** pilot attempts at this temperature, including each attempt's burn-in |
| `status` | `ok` if both `v_status` and `g_status` are `ok`, else `unreliable` |
| `v_status`, `g_status` | `ok` / `unreliable` / `unavailable`, decided separately |
| `extension_count` | number of pilot extensions (attempts − 1) |
| `fallback_reason` | empty if no fallback; otherwise what was filled and from which temperatures |

Estimator definitions (outline Step 6):

- `ρ(k)` from the mean-subtracted series, zero-padded to `2n`, FFT; lag `k`
  divided by `(n − k)`, then normalized by `ρ(0)`.
- IPS: `Γ_m = ρ(2m) + ρ(2m+1)`, summed until the first `Γ_m ≤ 0`;
  `g = −1 + 2 Σ Γ_m`, `τ_int = g/2` (equivalent to `1 + 2 Σ_{k≥1} ρ(k)`).
- Sokal: smallest window `W` with `W ≥ 5·g(W)`, where `g(W) = 1 + 2 Σ_{k=1}^{W} ρ(k)`.
  In the `τ_int = 1/2 + Σρ` convention this is `W ≥ c·τ_int` with `c = 10`.
- Disagreement, computed before clipping:
  `|g_ips − g_sokal| / max(|g_ips|, |g_sokal|, eps)`; non-finite estimates are
  flagged directly and excluded.

### Diagnostics config: `configs/diagnostics.json`

All thresholds live here, are fixed before the comparison, and are copied to
`results/pilot/rep_<k>/pilot_diagnostics_config.json` on every run.

| Key | Meaning | Initial value |
|---|---|---|
| `min_eff_samples` | `g_status` unreliable if `n_pilot < min_eff_samples · g` (50·g = 100·τ_int) | 50 |
| `v_near_zero` | `v_status` unavailable if `v_raw` < this or non-finite | 1e-12 |
| `max_disagreement` | `g_status` unreliable if IPS/Sokal disagreement exceeds this | 0.3 |
| `eps` | floor in the disagreement denominator | 1e-12 |
| `extension_factor` | length multiplier per extension | 2 |
| `max_extension_factor` | cap on pilot length relative to the starting length | 4 |

`v_near_zero = 1e-12` is only a division guard that catches effectively
constant series. At L=32 the smallest change in `abs_m` is `2/N`, and a
single such deviation in 50,000 samples already gives `v ≈ 8e-11`, so any
series that moves at all clears the threshold. Low but real variance (e.g.
a nearly frozen low-temperature chain) is handled by `min_eff_samples`, not
by this threshold.

### Pilot extension and fallback

`python3 scripts/diagnostics.py --input results/pilot/rep_<k>` reads every
`run_<a>/` in the replicate. Each temperature is diagnosed on the **last**
attempt that contains it; attempts restart from scratch and are never
concatenated. `pilot_cost` sums `threads × task_seconds` over all attempts at
that temperature, and `extension_count` = attempts − 1.

- **Extension.** A temperature is extended if `v_status` is not `ok` or
  `g_status` is not `ok`, and its next length (`extension_factor` × current)
  is ≤ `max_extension_factor` × its `run_001` length (the starting length).
  The script then writes `run_<a+1>/pilot_config.json` (only those
  temperatures, per-temperature `sweeps`, seed `derive_seed(seed_base, 1, k, a+1)`)
  plus `extension.json` (reasons), prints the runner command, and does
  **not** write `pilot_diagnostics.csv`. Any older CSV is renamed to
  `pilot_diagnostics.superseded.csv`. Rerun the script after the attempt has run.
- **Fallback.** Once nothing can be extended (cap reached, or `--no-extend`),
  missing values are filled from the originally reliable temperatures only,
  using neighbors in `T` (filled values are never neighbors):
  `g` = max of the nearest reliable values on both sides, one side → that
  value, none → 1, then clipped to ≥ 1; `v` = the same rule, and if no
  temperature has a usable variance `v` stays empty and the adaptive
  strategies allocate uniformly. An unreliable `g` does not change `v`.
  Each filled row records the values, source temperatures and cause in
  `fallback_reason`. The written CSV is directly usable by `allocate_budget.py`.
- **Static cap check** (once, before the comparison):
  `python3 scripts/diagnostics.py --input results/pilot/rep_<k> --check-cap --budget-min <B> --n-min <n>`
  verifies worst-case `Σ pilot_cost` (every temperature extended to the cap,
  each attempt with burn-in, same definition as `pilot_cost`) plus
  `Σ c_i·(burnin + n_min)` ≤ the smallest budget level; exit code 1 if it
  exceeds. On `rep_000` with `x4`, `n_min = 10000`: 55.59 + 4.07 = 59.66 core-s,
  which only just fits a 60 core-s budget.

### Allocation outputs (per strategy: `uniform`, `variance`, `aware`)

Written to `--out` (normally `results/plans/rep_<k>/`):

- `<strategy>.json` — plan read directly by `./build/ising --plan`, same schema
  as `configs/production.example.json` (`L`, `init`, `q`, `master_seed`,
  `burnin_sweeps`, `phase: "production"`, `output_dir`, and per-temperature
  `{temperature_id, T, sweeps}`). `L`, `q`, `init`, `burnin_sweeps` and the
  temperature list come from `--base-config`. `sweeps` ≤ 2^31 − 1 (`config.hpp`
  reads it as a 32-bit `int`).
- `<strategy>_meta.csv` — per temperature: `temperature_id`, `T`, `a_i`,
  continuous `n_star`, integer `n`, `predicted_cost` (`c_i · n`, core-seconds,
  measurement only), `clipped_min`, `clipped_max`.
- `<strategy>_summary.json` — `strategy`, `rep`, `seed_base`, `master_seed`,
  `threads`, `n_min`, `n_max`, `cost_method`, `unit`, `budget_total`,
  `overheads` (`production_burnin`, `pilot`, `analysis`) with
  `analysis_cost_source`, `B_prod`, `predicted_cost` (`Σ c_i·n_i`),
  `predicted_total` (`predicted_cost` + overheads), `leftover`
  (`B_prod − predicted_cost`), `solver` (`uniform`, `bisection`, `all_caps`,
  `uniform_fallback`), `objective_continuous` / `objective_integer`
  (`Σ a_i/n_i` at `n_star` and at integer `n`), `rounding_loss`
  (their difference; adaptive only, `null` for uniform), `fallback_reason`
  (e.g. all `a_i = 0` → uniform), and the input paths and `output_dir`.
- `clipped_min` / `clipped_max` in the meta CSV are `1`/`0` flags taken from the
  continuous solution `n_star` (the active bound constraints).

Weights are `w_i = 1/M`. Variance-only uses `a_i = w_i·v_i`; aware uses
`a_i = w_i·g_i·v_i`.

### Cost accounting

- Unit: **core-seconds** everywhere.
- First-version cost per sweep, from the attempt used:
  `c_i ≈ threads × task_seconds / (burnin + n_pilot)`, `cost_method=approx_task_seconds`.
  `task_seconds` covers burn-in, production and CSV writing for the whole task
  (there is no production-only timer), so `c_i` includes burn-in and I/O time.
  It is valid only when pilot and production use the same hardware and
  thread configuration; `allocate_budget.py --threads` must equal the pilot's
  `threads_per_rank`.
- `pilot_cost_i = Σ_attempts threads × task_seconds` (includes every attempt's burn-in).
- Production burn-in overhead: `Σ_i c_i · burnin`.
- Analysis overhead: `--analysis-cost` in core-seconds (default 0), e.g.
  measured wall time of `diagnostics.py` × 1 core (example: `--analysis-cost 0.48`,
  the 0.48 s run on `rep_000/run_001`); deducted only for the adaptive
  strategies. Its source (`--analysis-cost-source`) is recorded in the summary JSON.
- `B_prod`:
  - uniform: `budget_total − Σ c_i·burnin`
  - adaptive: `budget_total − Σ c_i·burnin − Σ pilot_cost_i − analysis_cost`
    (pilot burn-in is already in `pilot_cost`; it is not deducted twice).
- This workstream outputs **predicted** cost only. D records actual
  core-seconds (including idle reserved cores); cluster queue time is
  recorded separately.

### Seeds

Every config gets one `master_seed`; the runner derives per-thread streams
via splitmix64 from `(master_seed, temperature_id, thread_id)`. The Python
side derives `master_seed` as:

```text
mix(x)  = splitmix64 finalizer on uint64 (wrapping arithmetic)
h       = mix(seed_base)
h       = mix(h ^ domain)      # domain: 1 = pilot, 2 = production
h       = mix(h ^ rep)         # replicate index k
h       = mix(h ^ sub)         # pilot: attempt_id; production: 0 uniform, 1 variance, 2 aware
master_seed = h & (2^53 − 1)
```

- Pilot seeds depend on `(rep, attempt)`; production seeds on
  `(rep, strategy)`. The three strategies never share a seed, and production
  seeds never equal pilot seeds (the domain tag separates them; the
  allocator also errors on any collision among seeds it has written).
- `config.hpp` accepts only exact non-negative integers ≤ 2^53 − 1; every seed
  is checked against that range before a config is written.
- `seed_base` is a command-line argument (default 2026) and is recorded in
  every summary.
- Exception: `results/pilot/rep_000/run_001` (the Step 0 development pilot)
  used the example config's `master_seed = 2026` unchanged. Real replicates
  start at `rep_001` and use derived seeds.

### Known limitations

- A nearly frozen series (e.g. a single `2/N` deviation) passes `v_near_zero`
  with `g ≈ 1`; that `g` is not physically meaningful, but it is harmless
  because `a_i` is tiny and the temperature gets `n_min`.
- `c_i` is approximate (`cost_method=approx_task_seconds`): it includes
  burn-in and CSV I/O and comes from one short pilot task, so it inherits
  wall-clock noise. In acceptance, actual per-sweep cost was typically
  1–6% above the pilot estimate; one task on a shared laptop ran at 1.8×.
  The allocator outputs predicted cost only; D records actual core-seconds.
- When a temperature stays unreliable at the extension cap, the outline
  fallback replaces its `g` by its neighbors' `g`, which can underestimate
  `g` at the hardest temperature. A more conservative alternative,
  `max(neighbors, own g_raw)`, is not implemented, to stay with the outline.
- Adaptive strategies pay for the pilot and analysis out of the same total;
  when the total budget is only a few times the pilot cost they can lose to
  uniform simply because `B_prod` is smaller.
- Only 1 rank × 1 thread was exercised here (Apple clang, no OpenMP/MPI).
  `c_i` is valid only for the pilot's hardware and thread configuration.

### Handoff notes for D (Steps 8–9)

Dependencies: C++17 + CMake for `build/ising`; Python 3 with NumPy only.

Per replicate `k` (`--seed-base` must be the same in every command):

```bash
# once: build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

# 1. pilot attempt 1 with derived seed
python3 scripts/make_pilot.py --base-config configs/pilot.example.json --rep <k> --seed-base 2026
OMP_NUM_THREADS=<p> ./build/ising --config results/pilot/rep_<k>/run_001/pilot_config.json

# 2. once, before the comparison: static cap check against the smallest budget level
python3 scripts/diagnostics.py --input results/pilot/rep_<k> --check-cap --budget-min <B_min> --n-min <n_min>

# 3. diagnostics; if it prints EXTENSION PENDING, run the printed command and repeat
python3 scripts/diagnostics.py --input results/pilot/rep_<k> --seed-base 2026
#    analysis cost = sum of the wall times (x 1 core) of ALL diagnostics passes of
#    this replicate, including those that produced extensions

# 4. three frozen plans
python3 scripts/allocate_budget.py --diagnostics results/pilot/rep_<k>/pilot_diagnostics.csv \
    --base-config configs/production.example.json --budget-total <B> \
    --n-min <n_min> --n-max <n_max> --rep <k> --seed-base 2026 --threads <p> \
    --analysis-cost <seconds> --analysis-cost-source "<how measured>"

# 5. production, one run per strategy (output_dir is in each plan)
OMP_NUM_THREADS=<p> ./build/ising --plan results/plans/rep_<k>/aware.json   # likewise uniform, variance
```

- **Budget levels** are decided in Step 9. The smallest level should be
  well above the worst-case cap-check total: 59.66 core-s for `rep_000`
  (L=32, 9 temperatures, `n_min = 10000`), so e.g. ≥ 120 core-s. Rerun the
  cap check for the final grid, `n_min` and thread configuration.
- **Two budget levels**: use a separate `--out` per level (e.g.
  `results/plans/rep_<k>/B<level>/`) and a matching `--production-root`, so
  plans and production outputs never overwrite each other.
- **Fields**: cost columns, `cost_method`, `pilot_cost`, `B_prod` and the
  summary JSON are defined above (Cost accounting, Allocation outputs).
  Report D's actual core-seconds next to `predicted_total`.
- **Extension and seed rules**: see "Pilot extension and fallback" and
  "Seeds". Production seeds depend on `(rep, strategy)` only, so the two
  budget levels of one replicate reuse the same three seeds.
- **Sample run**: `python3 scripts/acceptance_small.py` runs the whole chain
  on `configs/acceptance_small.json` (L=16, 5 temperatures, budget 15
  core-s) and writes a sample pilot, `pilot_diagnostics.csv`, plans and
  production under `results/acceptance/` (gitignored; ~1 min on an Apple
  M2). Use `--rep <k>` for a fresh run; existing directories are never
  overwritten. A development sample for the full grid is
  `results/pilot/rep_000/` with `results/plans/rep_000/` (budget 60 core-s).
- **Tests**: `python3 scripts/test_diagnostics.py` and
  `python3 scripts/test_allocate_budget.py` (both also run under pytest).

## Layout

```
include/ising/   lattice.hpp  metropolis.hpp  rng.hpp  parallel_runner.hpp  config.hpp
src/             hybrid_main.cpp  ising_main.cpp         (hybrid runner; original serial baseline)
scripts/         exact_enumeration.py  validate_serial.py  run_validation.sh  check_hybrid.py
                 diagnostics.py  allocate_budget.py  make_pilot.py  acceptance_small.py
                 test_diagnostics.py  test_allocate_budget.py       (Steps 6–7)
configs/         pilot.example.json  production.example.json  diagnostics.json  acceptance_small.json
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
