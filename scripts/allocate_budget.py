#!/usr/bin/env python3
"""Step 7 budget allocation: uniform, variance-only and autocorrelation-aware plans.

Reads results/pilot/rep_<k>/pilot_diagnostics.csv and a base config, and writes
three frozen production plans readable by `./build/ising --plan`, plus a
per-temperature meta CSV and a summary JSON for each (README "Step 6-7
interface").

Objective (outline Step 7): minimize sum_i a_i / n_i subject to
sum_i c_i n_i <= B_prod, n_min <= n_i <= n_max, with
    variance: a_i = w_i v_i,   aware: a_i = w_i g_i v_i,   w_i = 1/M.
Continuous solution n_i(lambda) = clip(sqrt(a_i / (lambda c_i)), n_min, n_max),
lambda found by bisection on log(lambda); then floor + greedy integer top-up
on gain a_i / (c_i n_i (n_i + 1)). The top-up is an integer approximation,
not an exact integer optimum.

Usage:
    python3 scripts/allocate_budget.py \
        --diagnostics results/pilot/rep_001/pilot_diagnostics.csv \
        --base-config configs/production.example.json \
        --budget-total 60 --n-min 10000 --n-max 2000000 \
        --rep 1 --threads 1 [--seed-base 2026] [--analysis-cost 0.48] \
        [--out results/plans/rep_001]
Dependencies: NumPy only.
"""
import argparse
import csv
import heapq
import json
import math
import os
import re
import sys

import numpy as np

STRATEGIES = ("uniform", "variance", "aware")  # index = seed sub-key
DOMAIN_PILOT = 1
DOMAIN_PRODUCTION = 2
SEED_MAX = 2**53 - 1   # config.hpp: master_seed is a JSON double, exact integer
SWEEPS_MAX = 2**31 - 1  # config.hpp: per-temperature sweeps is a 32-bit int
T_TOL = 5e-7
_U64 = (1 << 64) - 1


# --------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------
def _mix(z):
    """splitmix64 finalizer on uint64."""
    z &= _U64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64
    return z ^ (z >> 31)


def derive_seed(seed_base, domain, rep, sub):
    """master_seed for (seed_base, domain, rep, sub), reduced to [0, 2^53-1].

    domain: 1 pilot, 2 production. sub: pilot attempt_id, or strategy index
    (0 uniform, 1 variance, 2 aware).
    """
    for name, v in (("seed_base", seed_base), ("domain", domain), ("rep", rep), ("sub", sub)):
        if not isinstance(v, (int, np.integer)) or v < 0 or v > _U64:
            raise ValueError(f"{name} must be an integer in [0, 2^64-1], got {v!r}")
    h = _mix(int(seed_base))
    for x in (domain, rep, sub):
        h = _mix(h ^ int(x))
    seed = h & SEED_MAX
    check_seed(seed)
    return seed


def check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) \
            or not 0 <= seed <= SEED_MAX:
        raise ValueError(f"seed {seed!r} is not an integer in [0, 2^53-1]")


# --------------------------------------------------------------------------
# Input checks
# --------------------------------------------------------------------------
def check_bounds(n_min, n_max):
    for name, v in (("n_min", n_min), ("n_max", n_max)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {v!r}")
    if not 1 <= n_min <= n_max:
        raise ValueError(f"need 1 <= n_min <= n_max, got n_min={n_min}, n_max={n_max}")
    if n_max > SWEEPS_MAX:
        raise ValueError(f"n_max={n_max} exceeds 2^31-1 (config.hpp reads sweeps as int)")


def check_costs(c):
    c = np.asarray(c, dtype=float)
    if c.size == 0 or not np.all(np.isfinite(c)) or not np.all(c > 0):
        raise ValueError(f"every cost c_i must be finite and positive, got {c.tolist()}")


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------
def b_prod(c, burnin, budget_total, adaptive, pilot_cost=None, analysis_cost=0.0):
    """Production-measurement budget and the overhead items deducted from the total.

    uniform:  B_prod = total - sum c_i * burnin
    adaptive: B_prod = total - sum c_i * burnin - sum pilot_cost_i - analysis_cost
    pilot_cost already includes every pilot attempt's burn-in; it is not
    deducted twice. All values in core-seconds.
    """
    c = np.asarray(c, dtype=float)
    check_costs(c)
    if burnin < 0 or not math.isfinite(budget_total) or analysis_cost < 0:
        raise ValueError("burnin and analysis_cost must be >= 0 and budget_total finite")
    burn = float(np.sum(c) * burnin)
    pilot = analysis = 0.0
    if adaptive:
        if pilot_cost is None:
            raise ValueError("adaptive B_prod needs pilot_cost")
        pc = np.asarray(pilot_cost, dtype=float)
        if pc.shape != c.shape or not np.all(np.isfinite(pc)) or np.any(pc < 0):
            raise ValueError("pilot_cost must be finite, non-negative, one per temperature")
        pilot = float(pc.sum())
        analysis = float(analysis_cost)
    return {"production_burnin": burn, "pilot": pilot, "analysis": analysis,
            "B_prod": float(budget_total) - burn - pilot - analysis}


# --------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------
def _n_of_lambda(lam, a, c, n_min, n_max):
    n = np.full(a.shape, float(n_min))
    pos = a > 0
    n[pos] = np.clip(np.sqrt(a[pos] / (lam * c[pos])), n_min, n_max)
    return n


def solve_continuous(a, c, B, n_min, n_max, iters=200):
    """Continuous n_star with bounds; returns (n_star, solver).

    solver is "bisection" or "all_caps" (budget covers every a_i>0 at n_max and
    every a_i=0 at n_min; the leftover is kept). Raises if sum c_i n_min > B.
    """
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    check_costs(c)
    check_bounds(n_min, n_max)
    if a.shape != c.shape or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("a_i must be finite, non-negative, one per temperature")
    if np.dot(c, np.full(c.shape, float(n_min))) > B:
        raise ValueError(f"infeasible: sum c_i*n_min = {np.dot(c, np.full(c.shape, float(n_min))):.6g} "
                         f"> B_prod = {B:.6g}; raise the budget or lower n_min")
    pos = a > 0
    caps = np.where(pos, float(n_max), float(n_min))
    if np.dot(c, caps) <= B:
        return caps, "all_caps"
    # bracket: lam_hi -> every a_i>0 at n_min (cost <= B); lam_lo -> all at n_max (cost > B)
    ratio = a[pos] / c[pos]
    log_hi = math.log(ratio.max() / float(n_min) ** 2) + 1.0
    log_lo = math.log(ratio.min() / float(n_max) ** 2) - 1.0
    for _ in range(iters):
        mid = 0.5 * (log_lo + log_hi)
        if np.dot(c, _n_of_lambda(math.exp(mid), a, c, n_min, n_max)) > B:
            log_lo = mid
        else:
            log_hi = mid
        if log_hi - log_lo < 1e-14:
            break
    return _n_of_lambda(math.exp(log_hi), a, c, n_min, n_max), "bisection"


def integer_topup(n_star, a, c, B, n_max):
    """Floor, then greedily add sweeps by gain a_i / (c_i n_i (n_i+1)) within budget and n_max."""
    a = np.asarray(a, dtype=float)
    c = np.asarray(c, dtype=float)
    n = np.floor(np.asarray(n_star, dtype=float)).astype(np.int64)
    remaining = B - float(np.dot(c, n))
    heap = [(-a[i] / (c[i] * n[i] * (n[i] + 1.0)), i)
            for i in range(len(n)) if a[i] > 0 and n[i] < n_max]
    heapq.heapify(heap)
    while heap:
        _, i = heapq.heappop(heap)
        if c[i] > remaining:
            continue  # unaffordable now and later (remaining only shrinks)
        n[i] += 1
        remaining -= c[i]
        if n[i] < n_max:
            heapq.heappush(heap, (-a[i] / (c[i] * n[i] * (n[i] + 1.0)), i))
    return n


def uniform_allocation(c, B, n_min, n_max):
    """Common n = clip(floor(B / sum c), n_min, n_max); no top-up, leftover kept."""
    c = np.asarray(c, dtype=float)
    check_costs(c)
    check_bounds(n_min, n_max)
    total_c = float(c.sum())
    if total_c * n_min > B:
        raise ValueError(f"infeasible: sum c_i*n_min = {total_c * n_min:.6g} > B_prod = {B:.6g}")
    n_cont = min(max(B / total_c, float(n_min)), float(n_max))
    n_int = int(min(max(math.floor(B / total_c), n_min), n_max))
    return np.full(c.shape, n_cont), np.full(c.shape, n_int, dtype=np.int64)


def weights(strategy, v, g):
    """a_i for an adaptive strategy, w_i = 1/M."""
    v = np.asarray(v, dtype=float)
    w = 1.0 / len(v)
    if strategy == "variance":
        return w * v
    if strategy == "aware":
        return w * np.asarray(g, dtype=float) * v
    raise ValueError(f"no weights for strategy {strategy!r}")


def objective(a, n):
    return float(np.sum(np.asarray(a, dtype=float) / np.asarray(n, dtype=float)))


def allocate(strategy, v, g, c, B, n_min, n_max):
    """Allocate one strategy given B_prod. Returns a dict with n_star, n, a, solver, ..."""
    c = np.asarray(c, dtype=float)
    res = {"strategy": strategy, "a": None, "fallback_reason": "", "rounding_loss": None,
           "objective_continuous": None, "objective_integer": None}
    if strategy == "uniform":
        res["n_star"], res["n"] = uniform_allocation(c, B, n_min, n_max)
        res["solver"] = "uniform"
    else:
        a = weights(strategy, v, g)
        if not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError(f"{strategy}: a_i must be finite and non-negative")
        res["a"] = a
        if not np.any(a > 0):
            res["n_star"], res["n"] = uniform_allocation(c, B, n_min, n_max)
            res["solver"] = "uniform_fallback"
            res["fallback_reason"] = "all a_i = 0 (no usable variance); allocated uniformly"
        else:
            n_star, solver = solve_continuous(a, c, B, n_min, n_max)
            res["n_star"], res["solver"] = n_star, solver
            res["n"] = integer_topup(n_star, a, c, B, n_max)
            res["objective_continuous"] = objective(a, n_star)
            res["objective_integer"] = objective(a, res["n"])
            res["rounding_loss"] = res["objective_integer"] - res["objective_continuous"]
    res["predicted_cost"] = float(np.dot(c, res["n"]))
    res["leftover"] = float(B) - res["predicted_cost"]
    res["clipped_min"] = res["n_star"] <= n_min
    res["clipped_max"] = res["n_star"] >= n_max
    return res


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def _num(s):
    s = (s or "").strip()
    return float(s) if s else float("nan")


def load_diagnostics(path):
    need = ("temperature_id", "T", "attempt_id", "v", "g", "c", "cost_method", "pilot_cost")
    with open(path) as f:
        reader = csv.DictReader(f)
        missing = [k for k in need if k not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no rows")
    rows.sort(key=lambda r: int(r["temperature_id"]))
    ids = [int(r["temperature_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate temperature_id")
    methods = {r["cost_method"] for r in rows}
    if len(methods) != 1:
        raise ValueError(f"{path}: mixed cost_method {sorted(methods)}")
    d = {
        "ids": ids,
        "T": np.array([float(r["T"]) for r in rows]),
        "attempt_ids": sorted({int(r["attempt_id"]) for r in rows}),
        "v": np.array([_num(r["v"]) for r in rows]),
        "g": np.array([_num(r["g"]) for r in rows]),
        "c": np.array([_num(r["c"]) for r in rows]),
        "pilot_cost": np.array([_num(r["pilot_cost"]) for r in rows]),
        "cost_method": methods.pop(),
    }
    if not np.all(np.isfinite(d["T"])):
        raise ValueError(f"{path}: non-finite T")
    check_costs(d["c"])
    if not np.all(np.isfinite(d["pilot_cost"])) or np.any(d["pilot_cost"] < 0):
        raise ValueError(f"{path}: pilot_cost must be finite and non-negative")
    v_missing = ~np.isfinite(d["v"])
    if v_missing.all():
        d["v"] = np.zeros_like(d["v"])  # no usable variance -> adaptive falls back to uniform
        d["g"] = np.ones_like(d["g"])
        d["v_note"] = "no temperature has a usable variance"
    elif v_missing.any():
        bad = [i for i, m in zip(ids, v_missing) if m]
        raise ValueError(f"{path}: empty v for temperature_id {bad}; run the Step 4 fallback first")
    else:
        d["v_note"] = ""
    if np.any(d["v"] < 0):
        raise ValueError(f"{path}: negative v")
    if not np.all(np.isfinite(d["g"])) or np.any(d["g"] < 1):
        bad = [i for i, x in zip(ids, d["g"]) if not (np.isfinite(x) and x >= 1)]
        raise ValueError(f"{path}: g missing or < 1 for temperature_id {bad}; "
                         "run the Step 4 fallback first")
    return d


def pilot_runs(rep_dir, attempt_ids, threads):
    """Check every pilot attempt in rep_dir used `threads`.

    Returns (master_seeds, pilot_configs) where pilot_configs maps run name to
    that attempt's pilot_config.json.
    """
    runs = sorted(n for n in os.listdir(rep_dir)
                  if re.fullmatch(r"run_\d+", n) and os.path.isdir(os.path.join(rep_dir, n)))
    found = {int(n[4:]) for n in runs}
    missing = [a for a in attempt_ids if a not in found]
    if missing:
        raise ValueError(f"{rep_dir}: pilot attempts {missing} referenced by diagnostics not found")
    seeds, configs = [], {}
    for n in runs:
        cfg_path = os.path.join(rep_dir, n, "pilot_config.json")
        if not os.path.isfile(cfg_path):
            raise ValueError(f"{rep_dir}/{n}: missing pilot_config.json")
        with open(cfg_path) as f:
            configs[n] = json.load(f)
        meta = {}
        with open(os.path.join(rep_dir, n, "run_metadata.txt")) as f:
            for line in f:
                if "=" in line:
                    k, v = line.rstrip("\n").split("=", 1)
                    meta[k] = v
        t = int(meta.get("threads_per_rank", "-1"))
        if t != threads:
            raise ValueError(f"{rep_dir}/{n}: threads_per_rank={t} differs from --threads={threads}; "
                             "c_i is only valid for the pilot's thread configuration")
        if "master_seed" in meta:
            seeds.append(int(meta["master_seed"]))
    return seeds, configs


PHYSICS_KEYS = ("L", "q", "init")


def check_pilot_physics(base, pilot_configs, base_path):
    """L, q and init of the base config must equal every pilot attempt's.

    burnin_sweeps may differ (pilot vs production); returns the pilot burn-ins
    per attempt for the summary.
    """
    burnins = {}
    for name, pc in sorted(pilot_configs.items()):
        for k in PHYSICS_KEYS:
            if k not in pc:
                raise ValueError(f"{name}/pilot_config.json: missing {k}")
            if pc[k] != base[k]:
                raise ValueError(f"{base_path}: {k}={base[k]!r} differs from pilot {name} "
                                 f"{k}={pc[k]!r}; c_i, v_i and g_i were measured for the pilot's model")
        burnins[name] = pc.get("burnin_sweeps")
    return burnins


def load_base(path, diag):
    with open(path) as f:
        base = json.load(f)
    for k in ("L", "init", "q", "burnin_sweeps", "temperatures"):
        if k not in base:
            raise ValueError(f"{path}: missing {k}")
    temps = sorted(base["temperatures"], key=lambda t: int(t["temperature_id"]))
    ids = [int(t["temperature_id"]) for t in temps]
    if ids != diag["ids"]:
        raise ValueError(f"{path}: temperature_ids {ids} != diagnostics {diag['ids']}")
    for t, T in zip(temps, diag["T"]):
        if not math.isfinite(float(t["T"])):
            raise ValueError(f"{path}: non-finite T for id {t['temperature_id']}: {t['T']!r}")
        if abs(float(t["T"]) - T) > T_TOL:
            raise ValueError(f"{path}: T mismatch for id {t['temperature_id']}: {t['T']} vs {T}")
    burnin = base["burnin_sweeps"]
    if isinstance(burnin, bool) or not isinstance(burnin, int) or burnin < 0:
        raise ValueError(f"{path}: burnin_sweeps must be a non-negative integer")
    return base, temps


def write_outputs(out, strategy, res, base, temps, seed, output_dir, summary):
    plan = {"L": base["L"], "init": base["init"], "q": base["q"], "master_seed": seed,
            "burnin_sweeps": base["burnin_sweeps"],
            "temperatures": [{"temperature_id": int(t["temperature_id"]), "T": t["T"],
                              "sweeps": int(n)} for t, n in zip(temps, res["n"])],
            "phase": "production", "output_dir": output_dir}
    for t in plan["temperatures"]:
        if not 1 <= t["sweeps"] <= SWEEPS_MAX:
            raise ValueError(f"{strategy}: sweeps {t['sweeps']} out of range")
    with open(os.path.join(out, f"{strategy}.json"), "w") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
    c = summary["_c"]
    with open(os.path.join(out, f"{strategy}_meta.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["temperature_id", "T", "a_i", "n_star", "n", "predicted_cost",
                    "clipped_min", "clipped_max"])
        for i, t in enumerate(temps):
            w.writerow([int(t["temperature_id"]), t["T"],
                        "" if res["a"] is None else repr(float(res["a"][i])),
                        repr(float(res["n_star"][i])), int(res["n"][i]),
                        repr(float(c[i] * res["n"][i])),
                        int(res["clipped_min"][i]), int(res["clipped_max"][i])])
    summary = {k: v for k, v in summary.items() if not k.startswith("_")}
    with open(os.path.join(out, f"{strategy}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diagnostics", required=True, help="results/pilot/rep_<k>/pilot_diagnostics.csv")
    ap.add_argument("--base-config", required=True, help="source of L, q, init, burnin, temperatures")
    ap.add_argument("--budget-total", type=float, required=True, help="core-seconds")
    ap.add_argument("--n-min", type=int, required=True)
    ap.add_argument("--n-max", type=int, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--threads", type=int, required=True, help="must equal pilot threads_per_rank")
    ap.add_argument("--analysis-cost", type=float, default=0.0, help="core-seconds (default 0)")
    ap.add_argument("--analysis-cost-source", default=None,
                    help="how --analysis-cost was obtained (recorded in summaries)")
    ap.add_argument("--out", default=None, help="default results/plans/rep_<k>")
    ap.add_argument("--production-root", default="results/production",
                    help="plans write to <root>/rep_<k>/<strategy>")
    args = ap.parse_args(argv)

    if args.rep < 0:
        raise ValueError("--rep must be >= 0")
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.analysis_cost < 0 or not math.isfinite(args.analysis_cost):
        raise ValueError("--analysis-cost must be finite and >= 0")
    check_bounds(args.n_min, args.n_max)
    rep_tag = f"rep_{args.rep:03d}"
    rep_dir = os.path.dirname(os.path.abspath(args.diagnostics))
    m = re.fullmatch(r"rep_(\d+)", os.path.basename(rep_dir))
    if m and int(m.group(1)) != args.rep:
        raise ValueError(f"--rep {args.rep} does not match diagnostics directory {rep_dir}")

    diag = load_diagnostics(args.diagnostics)
    pilot_seeds, pilot_configs = pilot_runs(rep_dir, diag["attempt_ids"], args.threads)
    base, temps = load_base(args.base_config, diag)
    pilot_burnins = check_pilot_physics(base, pilot_configs, args.base_config)
    burnin = base["burnin_sweeps"]
    c = diag["c"]

    seeds = {s: derive_seed(args.seed_base, DOMAIN_PRODUCTION, args.rep, k)
             for k, s in enumerate(STRATEGIES)}
    if len(set(seeds.values())) != len(seeds) or set(seeds.values()) & set(pilot_seeds):
        raise ValueError(f"seed collision: production {seeds}, pilot {pilot_seeds}")

    out = args.out or os.path.join("results", "plans", rep_tag)
    os.makedirs(out, exist_ok=True)
    analysis_source = args.analysis_cost_source or (
        "default (0)" if args.analysis_cost == 0 else "given on command line")

    print(f"{'strategy':>9} {'B_prod':>10} {'predicted':>10} {'leftover':>10} {'solver':>17}  sweeps per temperature_id")
    for strategy in STRATEGIES:
        adaptive = strategy != "uniform"
        budget = b_prod(c, burnin, args.budget_total, adaptive, diag["pilot_cost"],
                        args.analysis_cost)
        res = allocate(strategy, diag["v"], diag["g"], c, budget["B_prod"],
                       args.n_min, args.n_max)
        fallback = "; ".join(x for x in (res["fallback_reason"],
                                         diag["v_note"] if adaptive else "") if x)
        output_dir = os.path.join(args.production_root, rep_tag, strategy)
        summary = {
            "strategy": strategy, "rep": args.rep, "seed_base": args.seed_base,
            "master_seed": seeds[strategy], "threads": args.threads,
            "n_min": args.n_min, "n_max": args.n_max, "cost_method": diag["cost_method"],
            "unit": "core-seconds",
            "production_burnin_sweeps": burnin,
            "pilot_burnin_sweeps": pilot_burnins,
            "budget_total": args.budget_total,
            "overheads": {"production_burnin": budget["production_burnin"],
                          "pilot": budget["pilot"], "analysis": budget["analysis"]},
            "analysis_cost_source": analysis_source if adaptive else "not deducted (uniform)",
            "B_prod": budget["B_prod"],
            "predicted_cost": res["predicted_cost"],
            "predicted_total": res["predicted_cost"] + budget["production_burnin"]
                               + budget["pilot"] + budget["analysis"],
            "leftover": res["leftover"],
            "solver": res["solver"],
            "objective_continuous": res["objective_continuous"],
            "objective_integer": res["objective_integer"],
            "rounding_loss": res["rounding_loss"],
            "fallback_reason": fallback,
            "diagnostics": args.diagnostics, "base_config": args.base_config,
            "output_dir": output_dir,
            "_c": c,
        }
        write_outputs(out, strategy, res, base, temps, seeds[strategy], output_dir, summary)
        print(f"{strategy:>9} {budget['B_prod']:>10.4f} {res['predicted_cost']:>10.4f} "
              f"{res['leftover']:>10.2e} {res['solver']:>17}  {res['n'].tolist()}")
    print(f"\nwrote plans, meta and summaries for {', '.join(STRATEGIES)} to {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
