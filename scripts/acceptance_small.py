#!/usr/bin/env python3
"""Step 6-7 end-to-end acceptance on a small configuration.

Chain: make_pilot -> runner (run_001) -> static cap check -> diagnostics
(running every extension it asks for) -> allocate_budget -> runner on all
three plans -> checks. Uses only the public commands; never edits a plan.

Checks (exit 1 on any failure):
  * cap check passes for budget_total
  * final pilot_diagnostics.csv has v and g filled
  * every plan: predicted_cost <= B_prod, distinct seeds and output_dirs
  * every production temperature: samples read == plan sweeps, summary.csv
    sweeps == plan sweeps, run_metadata master_seed == plan master_seed

Usage:
    python3 scripts/acceptance_small.py [--config configs/acceptance_small.json] [--rep K]
Requires ./build/ising. Dependencies: NumPy only.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diagnostics import load_series, read_metadata  # noqa: E402
from make_pilot import make_pilot_config  # noqa: E402

RUNNER = "./build/ising"
STRATEGIES = ("uniform", "variance", "aware")


def sh(cmd, env=None):
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
    return p, dt


def run_ising(acc, flag, cfg_path, out_dir):
    env = dict(os.environ, OMP_NUM_THREADS=str(acc["threads"]))
    cmd = list(acc["launcher"]) + [RUNNER, flag, cfg_path]
    p, dt = sh(cmd, env)
    if p.returncode != 0:
        raise SystemExit(f"runner failed: {' '.join(cmd)}")
    with open(os.path.join(out_dir, "run_info.txt"), "w") as f:
        f.write(f"command=OMP_NUM_THREADS={acc['threads']} {' '.join(cmd)}\n"
                f"wall_seconds={dt:.3f}\nhardware={platform.machine()} {platform.processor()}\n"
                f"platform={platform.platform()}\n"
                f"build_info={subprocess.run([RUNNER, '--build-info'], capture_output=True, text=True).stdout.strip()}\n")
    return dt


def py(script, *args):
    return sh([sys.executable, os.path.join(HERE, script), *map(str, args)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/acceptance_small.json")
    ap.add_argument("--rep", type=int, default=None, help="override the config's rep")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        acc = json.load(f)
    rep = acc["rep"] if args.rep is None else args.rep
    tag = f"rep_{rep:03d}"
    rep_dir = os.path.join(acc["pilot_root"], tag)
    plans = os.path.join(acc["plans_root"], tag)
    failures = []

    # 1. pilot run_001
    pilot_cfg = make_pilot_config(acc["base"], rep, acc["seed_base"], acc["pilot_root"])
    base_path = os.path.join(rep_dir, "base_config.json")
    with open(base_path, "w") as f:
        json.dump(acc["base"], f, indent=2)
    dt = run_ising(acc, "--config", pilot_cfg, os.path.dirname(pilot_cfg))
    print(f"[pilot] run_001 done in {dt:.2f} s")

    # 2. static cap check
    p, _ = py("diagnostics.py", "--input", rep_dir, "--config", acc["diagnostics_config"],
              "--check-cap", "--budget-min", acc["budget_total"], "--n-min", acc["n_min"])
    print("[cap]  " + p.stdout.strip().replace("\n", "\n       "))
    if p.returncode != 0:
        failures.append("cap check exceeds budget_total")

    # 3. diagnostics, running each requested extension
    diag_passes = []
    for _ in range(10):
        p, diag_dt = py("diagnostics.py", "--input", rep_dir, "--config", acc["diagnostics_config"],
                        "--seed-base", acc["seed_base"])
        if p.returncode != 0:
            raise SystemExit("diagnostics failed")
        diag_passes.append(diag_dt)
        if "EXTENSION PENDING" not in p.stdout:
            break
        runs = sorted(n for n in os.listdir(rep_dir) if n.startswith("run_"))
        run_dir = os.path.join(rep_dir, runs[-1])
        ext = json.load(open(os.path.join(run_dir, "extension.json")))
        dt = run_ising(acc, "--config", os.path.join(run_dir, "pilot_config.json"), run_dir)
        print(f"[pilot] {runs[-1]} (extension of ids "
              f"{[t['temperature_id'] for t in ext['temperatures']]}) done in {dt:.2f} s")
    else:
        raise SystemExit("extension loop did not terminate")
    print(f"[diag] {len(diag_passes)} pass(es), total {sum(diag_passes):.2f} s "
          f"({', '.join(f'{d:.2f}' for d in diag_passes)})")
    diag_csv = os.path.join(rep_dir, "pilot_diagnostics.csv")
    rows = list(csv.DictReader(open(diag_csv)))
    for r in rows:
        print(f"       id {r['temperature_id']} T={float(r['T']):.3f} att={r['attempt_id']} "
              f"n={r['n_pilot']} g_raw={r['g_raw'] or '-'} g={r['g']} {r['v_status']}/{r['g_status']}"
              + (f"  [{r['fallback_reason'][:70]}...]" if r["fallback_reason"] else ""))
        if r["v"] == "" or r["g"] == "":
            failures.append(f"diagnostics id {r['temperature_id']}: empty v/g")

    # 4. allocation (analysis cost = summed wall time of every diagnostics pass x 1 core;
    #    the one-off static cap check is excluded)
    analysis = round(sum(diag_passes), 3)
    p, _ = py("allocate_budget.py", "--diagnostics", diag_csv, "--base-config", base_path,
              "--budget-total", acc["budget_total"], "--n-min", acc["n_min"],
              "--n-max", acc["n_max"], "--rep", rep, "--seed-base", acc["seed_base"],
              "--threads", acc["threads"], "--analysis-cost", analysis,
              "--analysis-cost-source", f"sum of {len(diag_passes)} diagnostics.py pass wall times x 1 core "
              "(acceptance; cap check excluded)",
              "--out", plans, "--production-root", acc["production_root"])
    if p.returncode != 0:
        raise SystemExit("allocate_budget failed")
    print("[alloc] " + p.stdout.strip().split("\n\n")[0].replace("\n", "\n        "))

    # 5. production for all three plans + checks
    seeds, outs = set(), set()
    print(f"\n{'strategy':>9} {'B_prod':>8} {'predicted':>9} {'+burnin':>8} {'actual':>8} {'wall':>6}  check")
    for s in STRATEGIES:
        plan_path = os.path.join(plans, f"{s}.json")
        plan = json.load(open(plan_path))
        summ = json.load(open(os.path.join(plans, f"{s}_summary.json")))
        out = plan["output_dir"]
        if os.path.exists(out):
            raise SystemExit(f"{out} already exists; refusing to overwrite")
        seeds.add(plan["master_seed"])
        outs.add(out)
        os.makedirs(out)
        dt = run_ising(acc, "--plan", plan_path, out)
        meta = read_metadata(os.path.join(out, "run_metadata.txt"))
        bad = []
        if int(meta["master_seed"]) != plan["master_seed"]:
            bad.append("seed")
        if summ["predicted_cost"] > summ["B_prod"]:
            bad.append("predicted > B_prod")
        summary = {int(r["temperature_id"]): r for r in csv.DictReader(open(os.path.join(out, "summary.csv")))}
        actual = 0.0
        for t in plan["temperatures"]:
            tid, n = t["temperature_id"], t["sweeps"]
            x = load_series(os.path.join(out, f"T_id_{tid}.csv"), float(summary[tid]["T"]))
            if len(x) != n or int(summary[tid]["sweeps"]) != n:
                bad.append(f"id {tid}: read {len(x)}, summary {summary[tid]['sweeps']}, plan {n}")
            actual += int(meta["threads_per_rank"]) * float(summary[tid]["task_seconds"])
        pred_all = summ["predicted_cost"] + summ["overheads"]["production_burnin"]
        print(f"{s:>9} {summ['B_prod']:>8.3f} {summ['predicted_cost']:>9.3f} {pred_all:>8.3f} "
              f"{actual:>8.3f} {dt:>6.1f}  {'OK' if not bad else 'FAIL ' + '; '.join(bad)}")
        failures += [f"{s}: {b}" for b in bad]
    if len(seeds) != 3 or len(outs) != 3:
        failures.append("plans share a seed or output_dir")
    print("  (predicted/+burnin are core-s; actual = sum threads*task_seconds, incl. burn-in and CSV I/O)")

    print("\nACCEPTANCE " + ("PASSED" if not failures else "FAILED:\n  " + "\n  ".join(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
