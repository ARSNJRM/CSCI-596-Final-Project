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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
