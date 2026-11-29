#!/usr/bin/env python3
"""Step 6 pilot diagnostics: variance, integrated autocorrelation, cost.

Reads one pilot run directory (runner output: T_id_<id>.csv, summary.csv,
run_metadata.txt, pilot_config.json) and writes, into the replicate directory
(default: the parent of the run directory, i.e. results/pilot/rep_<k>/):

    pilot_diagnostics.csv           one row per temperature (README "Step 6-7 interface")
    pilot_diagnostics_config.json   copy of the thresholds used

Observable: abs_m. Estimators (see README):
    rho(k)  zero-padded FFT, lag k divided by (n-k), normalized by rho(0)
    IPS     g = -1 + 2 * sum_m Gamma_m, Gamma_m = rho(2m)+rho(2m+1), stop at first Gamma_m <= 0
    Sokal   smallest W with W >= 5 g(W), g(W) = 1 + 2 sum_{k=1..W} rho(k)

Step 2 scope: single attempt per temperature. Pilot extension and fallback
filling (outline Step 6 item 7) are Step 4; rows that would need a fallback
are written with empty v/g and a fallback_reason saying so.

Usage:
    python3 scripts/diagnostics.py --input results/pilot/rep_000/run_001 \
                                   [--config configs/diagnostics.json] [--out DIR]
Dependencies: NumPy only.
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_serial import blocked_se  # noqa: E402  (reused, not copied)

CONFIG_KEYS = ("min_eff_samples", "v_near_zero", "max_disagreement", "eps",
               "extension_factor", "max_extension_factor")
OUT_COLUMNS = ("temperature_id", "T", "attempt_id", "n_pilot", "v_raw", "v",
               "g_ips", "g_sokal", "ips_lag", "sokal_window", "g_raw", "g",
               "c", "cost_method", "pilot_cost", "status", "v_status", "g_status",
               "extension_count", "fallback_reason")
T_TOL = 5e-7  # summary.csv / series CSV print T with 6 decimals


# --------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------
def autocorr(x):
    """Normalized autocorrelation rho(k), k = 0..n-1.

    Mean-subtracted, zero-padded to 2n (no circular wrap), lag k divided by
    its overlap length (n-k), then normalized by rho(0). Returns all-NaN if
    the series has zero variance.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("autocorr needs at least 2 samples")
    y = x - x.mean()
    nfft = 1 << (2 * n - 1).bit_length()  # >= 2n, power of two
    f = np.fft.rfft(y, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[:n] / (n - np.arange(n))
    if not acov[0] > 0:
        return np.full(n, np.nan)
    return acov / acov[0]


def ips(rho):
    """Initial positive sequence estimate.

    Returns (g, last_lag, truncated). last_lag is the largest lag whose rho
    entered the sum (None when the sequence was exhausted without a
    non-positive Gamma_m; truncated is then False and g uses every pair).
    """
    rho = np.asarray(rho, dtype=float)
    m_max = len(rho) // 2
    gamma = rho[0:2 * m_max:2] + rho[1:2 * m_max:2]
    nonpos = np.flatnonzero(~(gamma > 0))  # NaN counts as a stop
    if nonpos.size:
        k = int(nonpos[0])
        g = -1.0 + 2.0 * float(gamma[:k].sum())
        last_lag = 2 * k - 1 if k > 0 else None
        return g, last_lag, True
    return -1.0 + 2.0 * float(gamma.sum()), None, False


def sokal(rho, c=5.0):
    """Sokal automatic window: smallest W >= 1 with W >= c * g(W).

    c = 5 on g equals c = 10 on tau_int = 1/2 + sum rho. Returns (g, W);
    (nan, None) if no window satisfies the condition.
    """
    rho = np.asarray(rho, dtype=float)
    if len(rho) < 2 or not np.isfinite(rho[0]):
        return float("nan"), None
    g_w = 1.0 + 2.0 * np.cumsum(rho[1:])  # g(W) for W = 1..n-1
    W = np.arange(1, len(rho))
    ok = np.flatnonzero(W >= c * g_w)
    if not ok.size:
        return float("nan"), None
    i = int(ok[0])
    return float(g_w[i]), int(W[i])


def disagreement(g_ips, g_sokal, eps):
    """|g_ips - g_sokal| / max(|g_ips|, |g_sokal|, eps); NaN if either is non-finite."""
    if not (math.isfinite(g_ips) and math.isfinite(g_sokal)):
        return float("nan")
    return abs(g_ips - g_sokal) / max(abs(g_ips), abs(g_sokal), eps)


def blocked_se_curve(x, max_blocks=1024, min_blocks=20):
    """[(n_blocks, block_len, SE)], block count halving from max_blocks, ending at min_blocks.

    Uses validate_serial.blocked_se (drops remainder samples). Diagnostic only.
    """
    counts = []
    nb = max_blocks
    while nb > min_blocks:
        counts.append(nb)
        nb //= 2
    counts.append(min_blocks)
    return [(nb, len(x) // nb, blocked_se(x, nb)) for nb in counts if len(x) // nb >= 1]


# --------------------------------------------------------------------------
# Input loading and validation
# --------------------------------------------------------------------------
def _finite_float(s, what):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value in {what}: {s!r}")
    return v


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    for k in CONFIG_KEYS:
        if not (isinstance(cfg[k], (int, float)) and math.isfinite(cfg[k]) and cfg[k] >= 0):
            raise ValueError(f"{path}: {k} must be a finite non-negative number")
    return cfg


def read_metadata(path):
    meta = {}
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                meta[k] = v
    return meta


def load_run(run_dir):
    """Validate a pilot run directory and return its contents."""
    req = ["summary.csv", "run_metadata.txt", "pilot_config.json"]
    for name in req:
        if not os.path.isfile(os.path.join(run_dir, name)):
            raise FileNotFoundError(f"{run_dir}: missing {name}")
    m = re.fullmatch(r"run_(\d+)", os.path.basename(os.path.normpath(run_dir)))
    if not m:
        raise ValueError(f"{run_dir}: directory name must be run_<a>")
    attempt_id = int(m.group(1))

    meta = read_metadata(os.path.join(run_dir, "run_metadata.txt"))
    try:
        threads = int(meta["threads_per_rank"])
    except (KeyError, ValueError):
        raise ValueError(f"{run_dir}: run_metadata.txt lacks a valid threads_per_rank")
    if threads < 1:
        raise ValueError(f"{run_dir}: threads_per_rank must be >= 1")

    with open(os.path.join(run_dir, "pilot_config.json")) as f:
        pcfg = json.load(f)
    burnin = int(pcfg["burnin_sweeps"])
    cfg_T = {int(t["temperature_id"]): float(t["T"]) for t in pcfg["temperatures"]}

    summary = {}
    with open(os.path.join(run_dir, "summary.csv")) as f:
        for row in csv.DictReader(f):
            tid = int(row["temperature_id"])
            if tid in summary:
                raise ValueError(f"{run_dir}: duplicate temperature_id {tid} in summary.csv")
            summary[tid] = {
                "T": _finite_float(row["T"], "summary.csv T"),
                "sweeps": int(row["sweeps"]),
                "task_seconds": _finite_float(row["task_seconds"], "summary.csv task_seconds"),
            }
    if set(summary) != set(cfg_T):
        raise ValueError(f"{run_dir}: summary.csv temperature_ids {sorted(summary)} "
                         f"!= pilot_config.json {sorted(cfg_T)}")
    for tid, s in summary.items():
        if abs(s["T"] - cfg_T[tid]) > T_TOL:
            raise ValueError(f"{run_dir}: T mismatch for id {tid}: summary {s['T']} config {cfg_T[tid]}")
        if not s["task_seconds"] > 0:
            raise ValueError(f"{run_dir}: task_seconds must be > 0 for id {tid}")

    series = {}
    for tid in sorted(summary):
        path = os.path.join(run_dir, f"T_id_{tid}.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{run_dir}: missing T_id_{tid}.csv")
        series[tid] = load_series(path, summary[tid]["T"])
    extra = {int(m.group(1)) for f in os.listdir(run_dir)
             if (m := re.fullmatch(r"T_id_(\d+)\.csv", f))} - set(summary)
    if extra:
        raise ValueError(f"{run_dir}: T_id files without summary rows: {sorted(extra)}")
    return {"run_dir": run_dir, "attempt_id": attempt_id, "threads": threads,
            "burnin": burnin, "summary": summary, "series": series}


def load_series(path, T_expected):
    """Read abs_m from a runner CSV; check T, single chain, contiguous unique sweeps, finiteness."""
    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: empty file")
        col = {name: i for i, name in enumerate(header)}
        for need in ("T", "chain_id", "sweep", "abs_m"):
            if need not in col:
                raise ValueError(f"{path}: missing column {need}")
        rows = [r for r in reader if r]
    if not rows:
        raise ValueError(f"{path}: no samples")
    try:
        T = np.array([float(r[col["T"]]) for r in rows])
        sweep = np.array([int(r[col["sweep"]]) for r in rows])
        x = np.array([float(r[col["abs_m"]]) for r in rows])
    except (ValueError, IndexError) as e:
        raise ValueError(f"{path}: malformed row ({e})")
    if len({r[col["chain_id"]] for r in rows}) != 1:
        raise ValueError(f"{path}: more than one chain_id")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{path}: NaN/Inf in abs_m at sweeps {sweep[~np.isfinite(x)][:5].tolist()}")
    if np.any(np.abs(T - T_expected) > T_TOL):
        raise ValueError(f"{path}: T column does not match summary.csv T={T_expected}")
    if not np.array_equal(sweep, np.arange(sweep[0], sweep[0] + len(sweep))):
        raise ValueError(f"{path}: sweep indices not contiguous/unique/increasing")
    return x


# --------------------------------------------------------------------------
# Per-temperature diagnostics
# --------------------------------------------------------------------------
def diagnose(x, cfg):
    """Raw estimates and Step 6 status classification for one series."""
    n = len(x)
    out = {"n_pilot": n, "v_raw": float(np.var(x, ddof=1)) if n > 1 else float("nan"),
           "g_ips": float("nan"), "g_sokal": float("nan"), "ips_lag": None,
           "sokal_window": None, "ips_truncated": False, "disagreement": float("nan"),
           "reasons": []}
    v = out["v_raw"]
    if not (math.isfinite(v) and v >= cfg["v_near_zero"]):
        out["v_status"] = out["g_status"] = "unavailable"
        out["reasons"].append(f"variance {v:.3g} below v_near_zero or non-finite")
        return out
    out["v_status"] = "ok"

    rho = autocorr(x)
    out["g_ips"], out["ips_lag"], out["ips_truncated"] = ips(rho)
    out["g_sokal"], out["sokal_window"] = sokal(rho)
    out["disagreement"] = disagreement(out["g_ips"], out["g_sokal"], cfg["eps"])

    r = out["reasons"]
    if not math.isfinite(out["g_ips"]):
        r.append("IPS estimate non-finite")
    if not out["ips_truncated"]:
        r.append("IPS sequence exhausted without truncation")
    if not math.isfinite(out["g_sokal"]):
        r.append("Sokal window not found")
    elif math.isfinite(out["disagreement"]) and out["disagreement"] > cfg["max_disagreement"]:
        r.append(f"IPS/Sokal disagreement {out['disagreement']:.3f} > {cfg['max_disagreement']}")
    g_for_len = max(out["g_ips"], 1.0) if math.isfinite(out["g_ips"]) else float("inf")
    if n < cfg["min_eff_samples"] * g_for_len:
        r.append(f"n_pilot {n} < {cfg['min_eff_samples']}*g ({cfg['min_eff_samples'] * g_for_len:.0f})")
    out["g_status"] = "unreliable" if r else "ok"
    return out


def build_rows(run, cfg):
    rows, details = [], []
    threads, burnin = run["threads"], run["burnin"]
    for tid in sorted(run["summary"]):
        s, x = run["summary"][tid], run["series"][tid]
        d = diagnose(x, cfg)
        n = d["n_pilot"]
        if n != s["sweeps"]:
            print(f"warning: T_id_{tid}: read {n} samples, summary.csv says {s['sweeps']}",
                  file=sys.stderr)
        c = threads * s["task_seconds"] / (burnin + n)
        pilot_cost = threads * s["task_seconds"]  # single attempt in Step 2

        v_used = d["v_raw"] if d["v_status"] == "ok" else None
        g_used = max(d["g_ips"], 1.0) if d["g_status"] == "ok" else None
        pending = []
        if v_used is None:
            pending.append("v")
        if g_used is None:
            pending.append("g")
        fallback = (f"{'/'.join(pending)} needs fallback (not implemented until Step 4): "
                    + "; ".join(d["reasons"])) if pending else ""
        status = "ok" if d["v_status"] == "ok" and d["g_status"] == "ok" else "unreliable"
        rows.append({
            "temperature_id": tid, "T": f"{s['T']:.6f}", "attempt_id": run["attempt_id"],
            "n_pilot": n, "v_raw": _fmt(d["v_raw"]), "v": _fmt(v_used),
            "g_ips": _fmt(d["g_ips"]), "g_sokal": _fmt(d["g_sokal"]),
            "ips_lag": "" if d["ips_lag"] is None else d["ips_lag"],
            "sokal_window": "" if d["sokal_window"] is None else d["sokal_window"],
            "g_raw": _fmt(d["g_ips"]), "g": _fmt(g_used),
            "c": _fmt(c), "cost_method": "approx_task_seconds", "pilot_cost": _fmt(pilot_cost),
            "status": status, "v_status": d["v_status"], "g_status": d["g_status"],
            "extension_count": 0, "fallback_reason": fallback,
        })
        details.append((tid, s["T"], x, d))
    return rows, details


def _fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return repr(float(v))


def print_report(rows, details):
    print(f"{'id':>3} {'T':>6} {'n':>7} {'v_raw':>10} {'g_ips':>9} {'g_sokal':>9} "
          f"{'lag':>5} {'W':>5} {'disagr':>7} {'c[core-s/sweep]':>16} {'v/g status':>20}")
    for row, (_, _, _, d) in zip(rows, details):
        print(f"{row['temperature_id']:>3} {float(row['T']):>6.3f} {row['n_pilot']:>7} "
              f"{d['v_raw']:>10.3e} {d['g_ips']:>9.2f} {d['g_sokal']:>9.2f} "
              f"{str(row['ips_lag']):>5} {str(row['sokal_window']):>5} {d['disagreement']:>7.3f} "
              f"{float(row['c']):>16.3e} {d['v_status'] + '/' + d['g_status']:>20}")
        for reason in d["reasons"]:
            print(f"      - {reason}")
    print("\nBlocked SE curve of mean(abs_m) (diagnostic only; plateau should approach sqrt(g*v/n))")
    for tid, T, x, d in details:
        curve = blocked_se_curve(x)
        ref = math.sqrt(max(d["g_ips"], 1.0) * d["v_raw"] / len(x)) \
            if math.isfinite(d["g_ips"]) and d["v_status"] == "ok" else float("nan")
        pts = "  ".join(f"{bl}:{se:.2e}" for _, bl, se in curve)
        print(f"  id {tid} T={T:.3f} sqrt(gv/n)={ref:.2e} | block_len:SE  {pts}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="pilot run directory results/pilot/rep_<k>/run_<a>")
    ap.add_argument("--config", default="configs/diagnostics.json")
    ap.add_argument("--out", default=None, help="output directory (default: parent of --input)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    run = load_run(args.input)
    out_dir = args.out or os.path.dirname(os.path.normpath(args.input))
    os.makedirs(out_dir, exist_ok=True)

    rows, details = build_rows(run, cfg)
    out_csv = os.path.join(out_dir, "pilot_diagnostics.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    cfg_copy = dict(cfg)
    cfg_copy["_source"] = args.config
    cfg_copy["_input"] = args.input
    with open(os.path.join(out_dir, "pilot_diagnostics_config.json"), "w") as f:
        json.dump(cfg_copy, f, indent=2)
        f.write("\n")

    print_report(rows, details)
    print(f"\nwrote {out_csv} ({len(rows)} temperatures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
