#!/usr/bin/env python3
"""Tests for scripts/diagnostics.py (Step 6 core estimation).

Run with either:
    python3 scripts/test_diagnostics.py
    python3 -m pytest scripts/test_diagnostics.py

Pass criteria were fixed before the estimator was written:
  * FFT autocorrelation == direct summation,
    np.allclose(fft, direct, rtol=1e-10, atol=1e-12).
  * AR(1), phi in {0, 0.9, 0.99}, 20 fixed seeds per phi, n = 1e4 * tau_int:
    the MEAN of the 20 g estimates is within 5% of g = (1+phi)/(1-phi).
    This is the only pass/fail check on the long series. The spread of the
    20 estimates is printed next to Sokal's approximation sqrt(2(2W+1)/n)
    as a diagnostic only.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagnostics as dg  # noqa: E402

FFT_RTOL = 1e-10
FFT_ATOL = 1e-12
AR1_PHIS = (0.0, 0.9, 0.99)
AR1_SEEDS = 20
AR1_LEN_PER_TAU = 10_000
AR1_MEAN_TOL = 0.05


def direct_autocorr(x):
    """rho(k) by explicit summation: mean-subtracted, lag k divided by (n-k)."""
    x = np.asarray(x, dtype=float)
    y = x - x.mean()
    n = len(y)
    c = np.array([np.dot(y[: n - k], y[k:]) / (n - k) for k in range(n)])
    return c / c[0]


def ar1(phi, n, seed):
    """Stationary AR(1) x_t = phi x_{t-1} + eps_t, eps ~ N(0,1)."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n).tolist()
    x = [0.0] * n
    prev = rng.standard_normal() / np.sqrt(1.0 - phi * phi)
    for t in range(n):
        prev = phi * prev + eps[t]
        x[t] = prev
    return np.array(x)


def test_fft_autocorr_matches_direct():
    rng = np.random.default_rng(12345)
    cases = [
        rng.standard_normal(7),
        rng.standard_normal(64),
        ar1(0.8, 257, seed=7),
        np.cumsum(rng.standard_normal(100)),
    ]
    for x in cases:
        fft = dg.autocorr(x)
        direct = direct_autocorr(x)
        assert fft.shape == direct.shape
        assert np.allclose(fft, direct, rtol=FFT_RTOL, atol=FFT_ATOL), (
            len(x), np.max(np.abs(fft - direct)))


def test_constant_series_has_no_autocorr():
    rho = dg.autocorr(np.full(50, 0.75))
    assert np.all(np.isnan(rho))


def _ar1_estimates(phi):
    tau = (1.0 + phi) / (2.0 * (1.0 - phi))
    n = int(round(AR1_LEN_PER_TAU * tau))
    seed0 = 1000 * AR1_PHIS.index(phi)
    ips, sok, lags, wins = [], [], [], []
    for s in range(AR1_SEEDS):
        rho = dg.autocorr(ar1(phi, n, seed0 + s))
        g_i, lag, trunc = dg.ips(rho)
        g_s, w = dg.sokal(rho)
        assert trunc, f"IPS did not truncate (phi={phi}, seed={seed0 + s})"
        ips.append(g_i); lags.append(lag)
        sok.append(g_s); wins.append(w)
    return 2.0 * tau, n, np.array(ips), np.array(sok), np.array(lags), np.array(wins)


def _report(name, phi, g_true, n, est, W):
    rel_mean = est.mean() / g_true - 1.0
    rel_sd = est.std(ddof=1) / g_true
    sokal_sd = np.sqrt(2.0 * (2.0 * np.mean(W) + 1.0) / n)
    print(f"  {name:5s} phi={phi:<5} g_true={g_true:8.3f} mean={est.mean():8.3f} "
          f"rel_err={rel_mean:+.4f}  sd/g={rel_sd:.4f}  "
          f"sqrt(2(2W+1)/n)={sokal_sd:.4f} (W~{np.mean(W):.0f}, n={n})")
    return rel_mean


def test_ar1_mean_within_5_percent():
    failures = []
    for phi in AR1_PHIS:
        g_true, n, ips, sok, lags, wins = _ar1_estimates(phi)
        for name, est, W in (("IPS", ips, lags), ("Sokal", sok, wins)):
            rel = _report(name, phi, g_true, n, est, W)
            if abs(rel) > AR1_MEAN_TOL:
                failures.append((name, phi, rel))
    assert not failures, failures


def test_ips_flags_no_truncation():
    # rho stays positive to the end -> IPS sequence exhausted
    rho = np.linspace(1.0, 0.5, 10)
    g, lag, trunc = dg.ips(rho)
    assert not trunc and lag is None and np.isfinite(g)


def test_disagreement():
    assert dg.disagreement(10.0, 8.0, 1e-12) == 0.2
    assert np.isnan(dg.disagreement(float("nan"), 8.0, 1e-12))
    assert np.isnan(dg.disagreement(10.0, float("inf"), 1e-12))


def test_blocked_se_curve_reuses_validate_serial():
    import validate_serial
    x = np.random.default_rng(3).standard_normal(5000)
    curve = dg.blocked_se_curve(x)
    for nb, block_len, se in curve:
        assert block_len == len(x) // nb
        assert se == validate_serial.blocked_se(x, nb)
    assert [nb for nb, _, _ in curve] == sorted((nb for nb, _, _ in curve), reverse=True)
    assert curve[-1][0] == 20


# ==========================================================================
# Step 4: fallback, extension, cap, edge cases, end to end
# ==========================================================================
import csv  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402

CFG = {"min_eff_samples": 50, "v_near_zero": 1e-12, "max_disagreement": 0.3, "eps": 1e-12,
       "extension_factor": 2, "max_extension_factor": 4}


def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except (ValueError, FileNotFoundError):
        return True
    return False


def write_run(rep_dir, attempt, temps, burnin=100, threads=1, seed=2026, sec_per_sweep=1e-5,
              L=8, q=0.5, init="rand"):
    """Write a fake runner output. temps: [(tid, T, series)]."""
    d = os.path.join(rep_dir, f"run_{attempt:03d}")
    os.makedirs(d, exist_ok=True)
    cfg_path = os.path.join(d, "pilot_config.json")
    if not os.path.exists(cfg_path):  # extensions already have their config
        with open(cfg_path, "w") as f:
            json.dump({"L": L, "init": init, "q": q, "master_seed": seed,
                       "burnin_sweeps": burnin, "phase": "pilot", "output_dir": d,
                       "temperatures": [{"temperature_id": t, "T": T, "sweeps": len(x)}
                                        for t, T, x in temps]}, f)
    secs = {t: sec_per_sweep * (burnin + len(x)) * (1 + 0.01 * t) for t, _, x in temps}
    with open(os.path.join(d, "summary.csv"), "w") as f:
        f.write("temperature_id,T,rank,sweeps,abs_m,e,task_seconds,max_rank_seconds\n")
        for t, T, x in temps:
            f.write(f"{t},{T:.6f},0,{len(x)},{np.mean(x):.8f},-1.0,{secs[t]:.6f},"
                    f"{sum(secs.values()):.6f}\n")
    with open(os.path.join(d, "run_metadata.txt"), "w") as f:
        f.write(f"master_seed={seed}\nthreads_per_rank={threads}\n")
    for t, T, x in temps:
        with open(os.path.join(d, f"T_id_{t}.csv"), "w") as f:
            f.write("T,chain_id,sweep,abs_m,e\n")
            for k, v in enumerate(x):
                f.write(f"{T:.6f},0,{k},{float(v)!r},-1.0\n")
    return d, secs


def read_csv(path):
    with open(path) as f:
        return {int(r["temperature_id"]): r for r in csv.DictReader(f)}


def test_fallback_rules():
    T = [1.0, 2.0, 3.0, 4.0, 5.0]
    g = [2.0, 50.0, 9.0, 30.0, 0.5]
    # both sides -> max; filled values never neighbors; g<1 clipped; edges one-sided
    g_ok = [True, False, False, True, True]
    v = [1e-3, 5e-2, 2e-2, 4e-3, 1e-3]
    v_ok = [False, True, True, True, False]
    vu, gu, notes = dg.fill_fallback(T, v, v_ok, g, g_ok)
    assert gu[1] == 30.0 and gu[2] == 30.0          # max(2, 30), not using each other
    assert gu[0] == 2.0 and gu[3] == 30.0 and gu[4] == 1.0  # reliable kept, 0.5 -> 1
    assert vu[0] == 5e-2 and vu[4] == 4e-3          # one side only
    assert vu[1] == 5e-2 and not notes[1] == []     # g note only
    # temperatures are matched by T, not by list order
    vu2, gu2, _ = dg.fill_fallback([3.0, 1.0, 2.0], [1, 1, 1], [1, 1, 1],
                                   [7.0, 3.0, 99.0], [True, True, False])
    assert gu2[2] == 7.0
    # nothing reliable: g -> 1, v -> None
    vu3, gu3, _ = dg.fill_fallback([1.0, 2.0], [0, 0], [False, False], [5, 5], [False, False])
    assert vu3 == [None, None] and gu3 == [1.0, 1.0]


def test_worst_case_pilot_cost():
    c = np.array([1.0, 2.0])
    w = dg.worst_case_pilot_cost(c, burnin=10, start_len=np.array([100, 100]),
                                 factor=2, max_factor=4)
    # attempts 100, 200, 400, each with 10 burn-in
    assert np.allclose(w, c * (3 * 10 + 700))


def test_edge_constant_series_unavailable():
    d = dg.diagnose(np.full(1000, 0.98), CFG)
    assert d["v_status"] == "unavailable" and d["g_status"] == "unavailable"
    assert not np.isfinite(d["g_ips"])  # no "reliable g = 1"


def test_edge_nan_and_partial_row_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        x = ar1(0.5, 300, 1)
        rep = os.path.join(tmp, "rep_001")
        d, _ = write_run(rep, 1, [(0, 2.0, x)])
        path = os.path.join(d, "T_id_0.csv")
        lines = open(path).read().splitlines()
        lines[10] = "2.000000,0,9,nan,-1.0"
        open(path, "w").write("\n".join(lines) + "\n")
        assert _raises(dg.load_attempts, rep)
        lines[10] = "2.000000,0,9,0.5,-1.0"
        lines[-1] = "2.000000,0"  # truncated mid-line
        open(path, "w").write("\n".join(lines) + "\n")
        assert _raises(dg.load_attempts, rep)


def test_edge_truncated_series_uses_samples_read():
    with tempfile.TemporaryDirectory() as tmp:
        x = ar1(0.5, 3000, 2)
        rep = os.path.join(tmp, "rep_001")
        d, _ = write_run(rep, 1, [(0, 2.0, x), (1, 3.0, ar1(0.2, 3000, 3))])
        path = os.path.join(d, "T_id_0.csv")
        lines = open(path).read().splitlines()
        open(path, "w").write("\n".join(lines[:2001]) + "\n")  # header + 2000 rows
        per = dg.collect(dg.load_attempts(rep), CFG)
        assert per[0]["diag"]["n_pilot"] == 2000


def test_edge_nonfinite_T_rejected():
    for bad in ("nan", "inf"):
        with tempfile.TemporaryDirectory() as tmp:
            rep = os.path.join(tmp, "rep_001")
            d, _ = write_run(rep, 1, [(0, 2.0, ar1(0.5, 300, 1))])
            path = os.path.join(d, "T_id_0.csv")
            lines = open(path).read().splitlines()
            lines[5] = f"{bad},0,4,0.5,-1.0"
            open(path, "w").write("\n".join(lines) + "\n")
            try:
                dg.load_attempts(rep)
                raise AssertionError(f"T={bad} accepted")
            except ValueError as e:
                assert "non-finite T" in str(e), e


def test_attempts_must_share_L_q_init():
    for k, bad in (("L", 16), ("q", 0.4), ("init", "up")):
        with tempfile.TemporaryDirectory() as tmp:
            rep = os.path.join(tmp, "rep_001")
            write_run(rep, 1, [(0, 2.0, ar1(0.5, 300, 1)), (1, 3.0, ar1(0.2, 300, 2))])
            write_run(rep, 2, [(0, 2.0, ar1(0.5, 600, 3))], **{k: bad})
            assert _raises(dg.load_attempts, rep), k
    with tempfile.TemporaryDirectory() as tmp:  # burn-in may differ between attempts
        rep = os.path.join(tmp, "rep_001")
        write_run(rep, 1, [(0, 2.0, ar1(0.5, 300, 1))])
        write_run(rep, 2, [(0, 2.0, ar1(0.5, 600, 3))], burnin=200)
        assert len(dg.load_attempts(rep)) == 2


def _run_diag(rep, *extra):
    return dg.main(["--input", rep, "--config", _cfg_file(rep), *extra])


def _cfg_file(rep):
    path = os.path.join(os.path.dirname(rep), "diag_cfg.json")
    if not os.path.exists(path):
        json.dump(CFG, open(path, "w"))
    return path


def test_edge_all_unusable_then_uniform():
    import allocate_budget as ab
    with tempfile.TemporaryDirectory() as tmp:
        rep = os.path.join(tmp, "pilot", "rep_002")
        temps = [(i, T, np.full(400, 0.99)) for i, T in enumerate((1.5, 2.0, 2.5))]
        write_run(rep, 1, temps)
        assert _run_diag(rep, "--no-extend") == 0
        rows = read_csv(os.path.join(rep, "pilot_diagnostics.csv"))
        assert all(r["v"] == "" and r["g"] == "1.0" and r["status"] == "unreliable"
                   for r in rows.values())
        base = os.path.join(tmp, "base.json")
        json.dump({"L": 8, "init": "rand", "q": 0.5, "master_seed": 1, "burnin_sweeps": 100,
                   "temperatures": [{"temperature_id": i, "T": T} for i, T, _ in temps]},
                  open(base, "w"))
        out = os.path.join(tmp, "plans")
        assert ab.main(["--diagnostics", os.path.join(rep, "pilot_diagnostics.csv"),
                        "--base-config", base, "--budget-total", "1.0", "--n-min", "100",
                        "--n-max", "100000", "--rep", "2", "--threads", "1", "--out", out,
                        "--production-root", os.path.join(tmp, "prod")]) == 0
        for s in ("variance", "aware"):
            summ = json.load(open(os.path.join(out, f"{s}_summary.json")))
            assert summ["solver"] == "uniform_fallback" and summ["fallback_reason"]
        # insufficient budget: allocator errors, cap check fails
        assert _raises(ab.main, ["--diagnostics", os.path.join(rep, "pilot_diagnostics.csv"),
                                 "--base-config", base, "--budget-total", "0.001",
                                 "--n-min", "100", "--n-max", "100000", "--rep", "2",
                                 "--threads", "1", "--out", out])
        assert _run_diag(rep, "--check-cap", "--budget-min", "0.001", "--n-min", "100") == 1
        assert _run_diag(rep, "--check-cap", "--budget-min", "1000", "--n-min", "100") == 0


def _series_for(tid, n, seed):
    """Synthetic 'physics' per temperature."""
    if tid == 0:
        return np.full(n, 0.995)                 # frozen: v unavailable at every length
    phi = {1: 0.5, 2: 0.95, 3: 0.995, 4: 0.3}[tid]
    return 0.5 + 0.01 * ar1(phi, n, seed)


def test_end_to_end_extend_fill_allocate():
    import allocate_budget as ab
    T = {0: 1.5, 1: 2.0, 2: 2.27, 3: 2.35, 4: 3.0}
    n0 = 1000
    with tempfile.TemporaryDirectory() as tmp:
        rep = os.path.join(tmp, "pilot", "rep_003")
        _, secs1 = write_run(rep, 1, [(t, T[t], _series_for(t, n0, 100 + t)) for t in T])
        all_secs = {1: secs1}
        # loop: diagnostics -> (extension config) -> fake run -> diagnostics ...
        for _ in range(10):
            assert _run_diag(rep) == 0
            if os.path.exists(os.path.join(rep, "pilot_diagnostics.csv")):
                break
            a = max(int(n[4:]) for n in os.listdir(rep) if n.startswith("run_"))
            run_dir = os.path.join(rep, f"run_{a:03d}")
            pc = json.load(open(os.path.join(run_dir, "pilot_config.json")))
            ext = json.load(open(os.path.join(run_dir, "extension.json")))
            assert pc["phase"] == "pilot" and pc["output_dir"] == run_dir
            assert pc["master_seed"] == ab.derive_seed(2026, ab.DOMAIN_PILOT, 3, a)
            assert "pilot_sweeps" not in pc and [t["temperature_id"] for t in ext["temperatures"]] \
                == [t["temperature_id"] for t in pc["temperatures"]]
            prev = read_attempt_lengths(rep)
            for t in pc["temperatures"]:
                assert t["sweeps"] == 2 * prev[t["temperature_id"]]  # doubled
                assert t["sweeps"] <= 4 * n0                          # cap respected
            # rerunning diagnostics before the attempt is run must fail
            assert _raises(dg.main, ["--input", rep, "--config", _cfg_file(rep)])
            _, secs = write_run(rep, a, [(t["temperature_id"], t["T"],
                                          _series_for(t["temperature_id"], t["sweeps"], 1000 * a + t["temperature_id"]))
                                         for t in pc["temperatures"]],
                                seed=pc["master_seed"])
            all_secs[a] = secs
        else:
            raise AssertionError("extension loop did not terminate")

        rows = read_csv(os.path.join(rep, "pilot_diagnostics.csv"))
        # every row usable by the allocator: v and g filled, g >= 1
        assert all(r["v"] != "" and float(r["g"]) >= 1 for r in rows.values())
        # frozen temperature: extended to the cap (1000 -> 2000 -> 4000), then filled
        r0 = rows[0]
        assert r0["v_status"] == "unavailable" and r0["status"] == "unreliable"
        assert int(r0["extension_count"]) == 2 and int(r0["n_pilot"]) == 4 * n0
        assert "cap reached" in r0["fallback_reason"] and "v filled" in r0["fallback_reason"]
        ok_g = {t: float(r["g"]) for t, r in rows.items() if r["g_status"] == "ok"}
        ok_v = {t: float(r["v"]) for t, r in rows.items() if r["v_status"] == "ok"}
        right0 = min((t for t in ok_v), key=lambda t: T[t])
        assert float(r0["v"]) == ok_v[right0]  # one side only (lowest T)
        # pilot_cost accumulates every attempt (incl. burn-in) for that temperature
        for t, r in rows.items():
            expect = sum(s[t] for s in all_secs.values() if t in s)
            assert abs(float(r["pilot_cost"]) - expect) < 1e-9, (t, r["pilot_cost"], expect)
            assert int(r["extension_count"]) == sum(1 for s in all_secs.values() if t in s) - 1
        assert rows[1]["extension_count"] == "0" and rows[1]["fallback_reason"] == ""
        # slowest chain: g stays unreliable at the cap, filled with max of reliable neighbors
        r3 = rows[3]
        assert r3["g_status"] == "unreliable" and r3["v_status"] == "ok"
        assert float(r3["v"]) == float(r3["v_raw"])  # unreliable g does not touch v
        lo = max((t for t in ok_g if T[t] < T[3]), key=lambda t: T[t])
        hi = min((t for t in ok_g if T[t] > T[3]), key=lambda t: T[t])
        assert float(r3["g"]) == max(ok_g[lo], ok_g[hi])
        assert sum(1 for _ in open(os.path.join(rep, "pilot_attempts.csv"))) - 1 == \
            sum(len(s) for s in all_secs.values())

        # allocator runs UNCHANGED on the filled table
        base = os.path.join(tmp, "base.json")
        json.dump({"L": 8, "init": "rand", "q": 0.5, "master_seed": 1, "burnin_sweeps": 100,
                   "temperatures": [{"temperature_id": t, "T": T[t]} for t in T]}, open(base, "w"))
        out = os.path.join(tmp, "plans")
        assert ab.main(["--diagnostics", os.path.join(rep, "pilot_diagnostics.csv"),
                        "--base-config", base, "--budget-total", "5", "--n-min", "500",
                        "--n-max", "10000000", "--rep", "3", "--threads", "1", "--out", out,
                        "--production-root", os.path.join(tmp, "prod")]) == 0
        aware = json.load(open(os.path.join(out, "aware_summary.json")))
        assert abs(aware["overheads"]["pilot"]
                   - sum(float(r["pilot_cost"]) for r in rows.values())) < 1e-9
        assert aware["predicted_cost"] <= aware["B_prod"] and aware["fallback_reason"] == ""
        pilot_seeds = {ab.derive_seed(2026, ab.DOMAIN_PILOT, 3, a) for a in all_secs if a > 1}
        for s in ab.STRATEGIES:
            plan = json.load(open(os.path.join(out, f"{s}.json")))
            assert len(plan["temperatures"]) == 5 and plan["master_seed"] not in pilot_seeds


def read_attempt_lengths(rep):
    """Length of each temperature's latest completed attempt."""
    out = {}
    for n in sorted(os.listdir(rep)):
        if n.startswith("run_") and os.path.exists(os.path.join(rep, n, "summary.csv")):
            for r in csv.DictReader(open(os.path.join(rep, n, "summary.csv"))):
                out[int(r["temperature_id"])] = int(r["sweeps"])
    return out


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
