#!/usr/bin/env python3
"""Tests for scripts/allocate_budget.py (Step 7 budget allocation).

Run with either:
    python3 scripts/test_allocate_budget.py
    python3 -m pytest scripts/test_allocate_budget.py

No outcome expectations (e.g. "critical temperatures get more sweeps") are
asserted; only the solver's mathematical properties, constraints and edge cases.
"""
import csv
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import allocate_budget as ab  # noqa: E402

A = np.array([1e-4, 4e-3, 2e-2, 5e-1, 3.0, 8e-2])
C = np.array([1.4e-5, 1.5e-5, 1.45e-5, 1.6e-5, 1.5e-5, 1.7e-5])


def _raises(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except ValueError:
        return True
    return False


def test_unconstrained_matches_closed_form():
    B = 50.0
    n_star, solver = ab.solve_continuous(A, C, B, n_min=1, n_max=2**31 - 1)
    closed = B * np.sqrt(A / C) / np.sum(np.sqrt(A * C))
    assert solver == "bisection"
    assert np.all(n_star > 1) and np.all(n_star < 2**31 - 1)  # really unconstrained
    assert np.allclose(n_star, closed, rtol=0.01), np.max(np.abs(n_star / closed - 1))


def test_unclipped_ratio_constant():
    B = 50.0
    n_min, n_max = 20_000, 1_500_000
    n_star, _ = ab.solve_continuous(A, C, B, n_min, n_max)
    free = (n_star > n_min) & (n_star < n_max)
    assert free.sum() >= 2 and (~free).sum() >= 1  # exercise a clipped case too
    ratio = n_star[free] * np.sqrt(C[free] / A[free])
    assert np.allclose(ratio, ratio[0], rtol=1e-9)


def test_predicted_cost_within_budget_all_strategies():
    v = np.array([4e-5, 4e-4, 2e-3, 1e-2, 2e-2, 5e-3])
    g = np.array([4.5, 12.0, 60.0, 300.0, 220.0, 18.0])
    for B in (3.0, 20.0, 50.0, 500.0):
        for strategy in ab.STRATEGIES:
            r = ab.allocate(strategy, v, g, C, B, n_min=10_000, n_max=2_000_000)
            cost = float(np.dot(C, r["n"]))
            assert cost <= B * (1 + 1e-12), (strategy, B, cost)
            assert r["n"].dtype.kind == "i"
            assert np.all(r["n"] >= 10_000) and np.all(r["n"] <= 2_000_000)
            assert abs(r["leftover"] - (B - cost)) < 1e-9


def test_uniform_all_identical_no_topup():
    B = 37.3
    n_star, n = ab.uniform_allocation(C, B, n_min=100, n_max=10**9)
    assert np.all(n == n[0])
    assert n[0] == int(np.floor(B / C.sum()))


def test_topup_uses_budget_and_respects_cap():
    B = 50.0
    n_star, _ = ab.solve_continuous(A, C, B, 1, 2**31 - 1)
    n = ab.integer_topup(n_star, A, C, B, n_max=2**31 - 1)
    assert np.all(n >= np.floor(n_star))
    left = B - np.dot(C, n)
    assert 0 <= left < C.max()  # nothing affordable left with uncapped temps
    n_capped = ab.integer_topup(np.floor(n_star), A, C, B, n_max=int(np.floor(n_star).max()))
    assert n_capped.max() <= int(np.floor(n_star).max())


def test_infeasible_budget_raises():
    assert _raises(ab.solve_continuous, A, C, 0.1, 10_000, 10**6)
    assert _raises(ab.uniform_allocation, C, 0.1, 10_000, 10**6)


def test_budget_above_all_caps_takes_caps():
    n_max = 1000
    n_star, solver = ab.solve_continuous(A, C, 1e6, 10, n_max)
    assert solver == "all_caps" and np.all(n_star == n_max)
    _, n = ab.uniform_allocation(C, 1e6, 10, n_max)
    assert np.all(n == n_max)
    r = ab.allocate("aware", A, np.ones_like(A), C, 1e6, 10, n_max)
    assert np.all(r["n"] == n_max) and r["leftover"] > 0


def test_some_zero_weights_stay_at_n_min():
    a = A.copy()
    a[[1, 4]] = 0.0
    n_min = 5_000
    for B in (5.0, 50.0, 1e6):
        n_star, _ = ab.solve_continuous(a, C, B, n_min, 10**7)
        assert np.all(n_star[[1, 4]] == n_min)
        n = ab.integer_topup(n_star, a, C, B, 10**7)
        assert np.all(n[[1, 4]] == n_min)


def test_all_zero_weights_fall_back_to_uniform():
    v = np.zeros_like(C)
    r = ab.allocate("variance", v, np.ones_like(C), C, 20.0, 100, 10**7)
    assert r["fallback_reason"] and r["solver"] == "uniform_fallback"
    assert np.all(r["n"] == r["n"][0])


def test_bounds_and_seed_validation():
    assert _raises(ab.check_bounds, 0, 10)
    assert _raises(ab.check_bounds, 10, 5)
    assert _raises(ab.check_bounds, 1, 2**31)
    ab.check_bounds(1, 2**31 - 1)
    assert _raises(ab.check_seed, 2**53)
    assert _raises(ab.check_seed, -1)
    assert _raises(ab.check_seed, 1.5)
    ab.check_seed(2**53 - 1)
    ab.check_seed(0)


def test_cost_validation():
    bad = C.copy(); bad[2] = 0.0
    assert _raises(ab.check_costs, bad)
    bad[2] = float("nan")
    assert _raises(ab.check_costs, bad)
    ab.check_costs(C)


def test_seeds_distinct_and_in_range():
    seeds = set()
    for rep in range(5):
        for k, s in enumerate(ab.STRATEGIES):
            seed = ab.derive_seed(2026, ab.DOMAIN_PRODUCTION, rep, k)
            ab.check_seed(seed)
            seeds.add(seed)
        for attempt in range(1, 4):
            seed = ab.derive_seed(2026, ab.DOMAIN_PILOT, rep, attempt)
            ab.check_seed(seed)
            seeds.add(seed)
    assert len(seeds) == 5 * (3 + 3)
    assert ab.derive_seed(2026, 2, 1, 0) == ab.derive_seed(2026, 2, 1, 0)


def test_b_prod_formulas():
    c = np.array([1.0, 2.0])
    pilot = np.array([10.0, 20.0])
    u = ab.b_prod(c, burnin=5, budget_total=100.0, adaptive=False, pilot_cost=pilot,
                  analysis_cost=3.0)
    assert u["production_burnin"] == 15.0 and u["pilot"] == 0.0 and u["analysis"] == 0.0
    assert u["B_prod"] == 85.0
    a = ab.b_prod(c, burnin=5, budget_total=100.0, adaptive=True, pilot_cost=pilot,
                  analysis_cost=3.0)
    assert a["pilot"] == 30.0 and a["analysis"] == 3.0 and a["B_prod"] == 52.0


# ---------------------------------------------------------------- end to end
def _make_fixture(tmp, threads=1, pilot=None):
    """pilot: overrides for run_001/pilot_config.json (L, q, init, burnin_sweeps)."""
    rep = os.path.join(tmp, "pilot", "rep_007")
    run = os.path.join(rep, "run_001")
    os.makedirs(run)
    with open(os.path.join(run, "run_metadata.txt"), "w") as f:
        f.write(f"master_seed=2026\nthreads_per_rank={threads}\n")
    temps = [{"temperature_id": i, "T": T} for i, T in enumerate((1.5, 2.27, 3.5))]
    pc = {"L": 32, "init": "rand", "q": 0.5, "master_seed": 2026, "burnin_sweeps": 20000,
          "temperatures": temps, "phase": "pilot", "pilot_sweeps": 50000, "output_dir": run}
    pc.update(pilot or {})
    with open(os.path.join(run, "pilot_config.json"), "w") as f:
        json.dump(pc, f)
    with open(os.path.join(rep, "pilot_diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["temperature_id", "T", "attempt_id", "v", "g",
                                          "c", "cost_method", "pilot_cost", "status"])
        w.writeheader()
        for t, v, g, c in zip(temps, (4e-5, 2e-2, 2e-3), (4.5, 230.0, 6.0),
                              (1.4e-5, 1.5e-5, 1.65e-5)):
            w.writerow({"temperature_id": t["temperature_id"], "T": f"{t['T']:.6f}",
                        "attempt_id": 1, "v": v, "g": g, "c": c,
                        "cost_method": "approx_task_seconds", "pilot_cost": 1.0,
                        "status": "ok"})
    base = os.path.join(tmp, "base.json")
    with open(base, "w") as f:
        json.dump({"L": 32, "init": "rand", "q": 0.5, "master_seed": 1,
                   "burnin_sweeps": 20000, "temperatures": temps,
                   "phase": "pilot", "pilot_sweeps": 50000, "output_dir": "x"}, f)
    return os.path.join(rep, "pilot_diagnostics.csv"), base


def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        diag, base = _make_fixture(tmp)
        out = os.path.join(tmp, "plans")
        rc = ab.main(["--diagnostics", diag, "--base-config", base, "--budget-total", "30",
                      "--n-min", "10000", "--n-max", "3000000", "--rep", "7",
                      "--threads", "1", "--analysis-cost", "0.48", "--out", out,
                      "--production-root", os.path.join(tmp, "production")])
        assert rc == 0
        seeds = set()
        for k, s in enumerate(ab.STRATEGIES):
            plan = json.load(open(os.path.join(out, f"{s}.json")))
            summ = json.load(open(os.path.join(out, f"{s}_summary.json")))
            meta = list(csv.DictReader(open(os.path.join(out, f"{s}_meta.csv"))))
            assert plan["phase"] == "production" and plan["L"] == 32
            assert plan["output_dir"].endswith(os.path.join("rep_007", s))
            assert [t["temperature_id"] for t in plan["temperatures"]] == [0, 1, 2]
            assert all(isinstance(t["sweeps"], int) for t in plan["temperatures"])
            assert "pilot_sweeps" not in plan and "production_sweeps" not in plan
            assert plan["master_seed"] == ab.derive_seed(2026, ab.DOMAIN_PRODUCTION, 7, k)
            assert summ["master_seed"] == plan["master_seed"]
            assert summ["predicted_cost"] <= summ["B_prod"] + 1e-12
            assert [int(r["n"]) for r in meta] == [t["sweeps"] for t in plan["temperatures"]]
            seeds.add(plan["master_seed"])
        assert len(seeds) == 3 and 2026 not in seeds
        u = json.load(open(os.path.join(out, "uniform_summary.json")))
        a = json.load(open(os.path.join(out, "aware_summary.json")))
        assert u["overheads"]["pilot"] == 0.0 and a["overheads"]["pilot"] == 3.0
        assert a["overheads"]["analysis"] == 0.48


def test_cli_threads_mismatch_errors():
    with tempfile.TemporaryDirectory() as tmp:
        diag, base = _make_fixture(tmp, threads=4)
        assert _raises(ab.main, ["--diagnostics", diag, "--base-config", base,
                                 "--budget-total", "30", "--n-min", "10000",
                                 "--n-max", "3000000", "--rep", "7", "--threads", "1",
                                 "--out", os.path.join(tmp, "plans")])


def _cli(tmp, diag, base, **over):
    args = {"--diagnostics": diag, "--base-config": base, "--budget-total": "30",
            "--n-min": "10000", "--n-max": "3000000", "--rep": "7", "--threads": "1",
            "--out": os.path.join(tmp, "plans"),
            "--production-root": os.path.join(tmp, "production")}
    args.update(over)
    return ab.main([x for kv in args.items() for x in kv])


def test_check_pilot_physics():
    base = {"L": 32, "q": 0.5, "init": "rand", "burnin_sweeps": 20000}
    ok = {"run_001": dict(base, burnin_sweeps=5000), "run_002": dict(base)}
    assert ab.check_pilot_physics(base, ok, "b") == {"run_001": 5000, "run_002": 20000}
    for k, bad in (("L", 16), ("q", 0.4), ("init", "up")):
        assert _raises(ab.check_pilot_physics, base,
                       {"run_001": dict(base), "run_002": dict(base, **{k: bad})}, "b")
    assert _raises(ab.check_pilot_physics, base, {"run_001": {"L": 32, "q": 0.5}}, "b")


def test_cli_rejects_physics_mismatch():
    for k, bad in (("L", 16), ("q", 0.4), ("init", "up")):
        with tempfile.TemporaryDirectory() as tmp:
            diag, base = _make_fixture(tmp, pilot={k: bad})
            assert _raises(_cli, tmp, diag, base), k


def test_cli_burnin_may_differ_and_is_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        diag, base = _make_fixture(tmp, pilot={"burnin_sweeps": 5000})
        assert _cli(tmp, diag, base) == 0
        summ = json.load(open(os.path.join(tmp, "plans", "aware_summary.json")))
        assert summ["production_burnin_sweeps"] == 20000
        assert summ["pilot_burnin_sweeps"] == {"run_001": 5000}


def test_rejects_nonfinite_T():
    with tempfile.TemporaryDirectory() as tmp:
        diag, base = _make_fixture(tmp)
        b = json.load(open(base))
        for bad in (float("nan"), float("inf")):
            b["temperatures"][1]["T"] = bad
            json.dump(b, open(base, "w"))  # writes NaN / Infinity, which json.load accepts
            assert _raises(_cli, tmp, diag, base), bad
        # non-finite T in the diagnostics table is rejected too
        diag2, base2 = os.path.join(tmp, "d2.csv"), os.path.join(tmp, "b2.json")
        lines = open(diag).read().splitlines()
        lines[2] = lines[2].replace("2.270000", "nan", 1)
        open(diag2, "w").write("\n".join(lines) + "\n")
        assert _raises(ab.load_diagnostics, diag2)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
