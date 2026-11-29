#!/usr/bin/env python3
"""Step 6 pilot diagnostics: variance, autocorrelation, cost, extension, fallback.

Reads every pilot attempt results/pilot/rep_<k>/run_<a>/ (runner output:
T_id_<id>.csv, summary.csv, run_metadata.txt, pilot_config.json) and, per
temperature, diagnoses the series of the LAST attempt that contains it
(attempts restart from scratch and are never concatenated).

Two outcomes:
  * Some temperature is unreliable (v unavailable or g unreliable) and its
    next length (x extension_factor) stays within max_extension_factor x the
    run_001 length: write run_<a+1>/pilot_config.json + extension.json with
    only those temperatures, a new derived seed and the longer length, and
    print the command to run. pilot_diagnostics.csv is NOT written (an older
    one is renamed to pilot_diagnostics.superseded.csv).
  * Otherwise (or with --no-extend): apply the outline Step 6 fallback and
    write, into rep_<k>/,
        pilot_diagnostics.csv           one row per temperature, v and g filled
        pilot_diagnostics_config.json   copy of the thresholds used
  Both outcomes write pilot_attempts.csv (seed, length, reason, timing per
  attempt and temperature).

Observable: abs_m. Estimators (see README):
    rho(k)  zero-padded FFT, lag k divided by (n-k), normalized by rho(0)
    IPS     g = -1 + 2 * sum_m Gamma_m, Gamma_m = rho(2m)+rho(2m+1), stop at first Gamma_m <= 0
    Sokal   smallest W with W >= 5 g(W), g(W) = 1 + 2 sum_{k=1..W} rho(k)

Usage:
    python3 scripts/diagnostics.py --input results/pilot/rep_001 \
        [--config configs/diagnostics.json] [--seed-base 2026] [--no-extend]
    # one-off static cap check (worst case: every temperature extended to the cap)
    python3 scripts/diagnostics.py --input results/pilot/rep_001 \
        --check-cap --budget-min 60 --n-min 10000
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
from allocate_budget import DOMAIN_PILOT, derive_seed  # noqa: E402  (one seed rule)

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
    if not cfg["extension_factor"] > 1 or not cfg["max_extension_factor"] >= 1:
        raise ValueError(f"{path}: need extension_factor > 1 and max_extension_factor >= 1")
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
    cfg_T = {int(t["temperature_id"]): _finite_float(t["T"], "pilot_config.json T")
             for t in pcfg["temperatures"]}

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
                "max_rank_seconds": _finite_float(row["max_rank_seconds"],
                                                  "summary.csv max_rank_seconds"),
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
    ext = {}
    ext_path = os.path.join(run_dir, "extension.json")
    if os.path.isfile(ext_path):
        with open(ext_path) as f:
            ext = {int(t["temperature_id"]): t["reason"] for t in json.load(f)["temperatures"]}
    return {"run_dir": run_dir, "attempt_id": attempt_id, "threads": threads,
            "burnin": burnin, "summary": summary, "series": series, "pcfg": pcfg,
            "master_seed": meta.get("master_seed", ""), "ext_reasons": ext}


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
    if not np.all(np.isfinite(T)):
        raise ValueError(f"{path}: non-finite T at sweeps {sweep[~np.isfinite(T)][:5].tolist()}")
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


# --------------------------------------------------------------------------
# Fallback (outline Step 6 item 7)
# --------------------------------------------------------------------------
def _nearest_ok(order_pos, ok_sorted, step):
    j = order_pos + step
    while 0 <= j < len(ok_sorted):
        if ok_sorted[j]:
            return j
        j += step
    return None


def fill_fallback(T, v, v_ok, g, g_ok):
    """Fill unavailable v and g from the ORIGINALLY reliable temperatures.

    Neighbors are the nearest reliable temperatures below and above in T;
    filled values never act as neighbors.
      g: max of both sides; one side -> that value; none -> 1; then clip >= 1.
      v: max of both sides; one side -> that value; no reliable v anywhere -> None
         (the allocator then allocates uniformly).
    Returns (v_used, g_used, notes) as lists; notes[i] is a list of strings.
    """
    T = np.asarray(T, dtype=float)
    order = np.argsort(T, kind="stable")
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))
    v_ok_s = [bool(v_ok[i]) for i in order]
    g_ok_s = [bool(g_ok[i]) for i in order]
    v_used, g_used, notes = [], [], []
    for i in range(len(T)):
        note = []
        if v_ok[i]:
            vu = float(v[i])
        else:
            src = [order[j] for j in (_nearest_ok(pos[i], v_ok_s, -1),
                                      _nearest_ok(pos[i], v_ok_s, +1)) if j is not None]
            if src:
                vu = max(float(v[k]) for k in src)
                note.append(f"v filled = {vu:.6g} (max of reliable neighbors "
                            + ", ".join(f"T={T[k]:.6g}" for k in src) + ")")
            else:
                vu = None
                note.append("no temperature has a usable variance; adaptive strategies allocate uniformly")
        if g_ok[i]:
            gu = max(float(g[i]), 1.0)
        else:
            src = [order[j] for j in (_nearest_ok(pos[i], g_ok_s, -1),
                                      _nearest_ok(pos[i], g_ok_s, +1)) if j is not None]
            if src:
                gu = max(max(float(g[k]), 1.0) for k in src)
                note.append(f"g filled = {gu:.6g} (max of reliable neighbors "
                            + ", ".join(f"T={T[k]:.6g}" for k in src) + ")")
            else:
                gu = 1.0
                note.append("g filled = 1 (no reliable g at any temperature)")
            gu = max(gu, 1.0)
        v_used.append(vu)
        g_used.append(gu)
        notes.append(note)
    return v_used, g_used, notes


# --------------------------------------------------------------------------
# Attempts, extension, static cap
# --------------------------------------------------------------------------
def resolve_rep_dir(path):
    path = os.path.normpath(path)
    if re.fullmatch(r"run_\d+", os.path.basename(path)):
        path = os.path.dirname(path)
    return path


def rep_index(rep_dir):
    m = re.fullmatch(r"rep_(\d+)", os.path.basename(os.path.normpath(rep_dir)))
    if not m:
        raise ValueError(f"{rep_dir}: directory name must be rep_<k>")
    return int(m.group(1))


def run_command(run_dir):
    return f"OMP_NUM_THREADS=<threads> ./build/ising --config {os.path.join(run_dir, 'pilot_config.json')}"


def load_attempts(rep_dir):
    """All run_<a> attempts in rep_dir, ascending. run_001 must cover every temperature."""
    names = sorted((n for n in os.listdir(rep_dir)
                    if re.fullmatch(r"run_\d+", n) and os.path.isdir(os.path.join(rep_dir, n))),
                   key=lambda n: int(n[4:]))
    if not names or int(names[0][4:]) != 1:
        raise ValueError(f"{rep_dir}: expected run_001 as the first pilot attempt")
    runs = []
    for n in names:
        d = os.path.join(rep_dir, n)
        if not os.path.isfile(os.path.join(d, "summary.csv")):
            raise ValueError(f"{d}: attempt has not been run (no summary.csv). Run:\n  {run_command(d)}")
        runs.append(load_run(d))
    all_ids = set(runs[0]["summary"])
    for r in runs[1:]:
        if not set(r["summary"]) <= all_ids:
            raise ValueError(f"{r['run_dir']}: temperatures not in run_001")
        for tid, s in r["summary"].items():
            if abs(s["T"] - runs[0]["summary"][tid]["T"]) > T_TOL:
                raise ValueError(f"{r['run_dir']}: T of id {tid} differs from run_001")
    for r in runs[1:]:
        for k in ("L", "q", "init"):
            if r["pcfg"].get(k) != runs[0]["pcfg"].get(k):
                raise ValueError(f"{r['run_dir']}: {k}={r['pcfg'].get(k)!r} differs from run_001 "
                                 f"{k}={runs[0]['pcfg'].get(k)!r}; attempts must simulate the same model")
    threads = {r["threads"] for r in runs}
    if len(threads) != 1:
        raise ValueError(f"{rep_dir}: attempts use different threads_per_rank {sorted(threads)}")
    return runs


def worst_case_pilot_cost(c, burnin, start_len, factor, max_factor):
    """Per-temperature pilot cost if every temperature is extended to the cap.

    Same definition as pilot_cost: sum over attempts of c_i * (burnin + length),
    lengths start_len * factor^j while <= start_len * max_factor.
    """
    c = np.asarray(c, dtype=float)
    start = np.asarray(start_len, dtype=float)
    total = np.zeros_like(c)
    mult = 1.0
    while mult <= max_factor * (1 + 1e-12):
        total += c * (burnin + start * mult)
        mult *= factor
    return total


def check_cap(runs, cfg, budget_min, n_min, prod_burnin=None):
    first = runs[0]
    ids = sorted(first["summary"])
    s = first["summary"]
    n0 = np.array([len(first["series"][t]) for t in ids], dtype=float)
    c = np.array([first["threads"] * s[t]["task_seconds"] / (first["burnin"] + len(first["series"][t]))
                  for t in ids])
    pb = first["burnin"] if prod_burnin is None else prod_burnin
    pilot = worst_case_pilot_cost(c, first["burnin"], n0, cfg["extension_factor"],
                                  cfg["max_extension_factor"])
    prod_min = c * (pb + n_min)
    total = float(pilot.sum() + prod_min.sum())
    return {"worst_case_pilot_cost": float(pilot.sum()), "production_minimum": float(prod_min.sum()),
            "total": total, "budget_min": budget_min, "ok": total <= budget_min}


def plan_extension(per_temp, cfg, no_extend):
    """Split unreliable temperatures into (to_extend [(tid, next_len, reason)], capped {tid: note})."""
    extend, capped = [], {}
    for tid, p in per_temp.items():
        d = p["diag"]
        if d["v_status"] == "ok" and d["g_status"] == "ok":
            continue
        reason = "; ".join(d["reasons"])
        if no_extend:
            capped[tid] = "extension disabled (--no-extend)"
            continue
        nxt = int(round(d["n_pilot"] * cfg["extension_factor"]))
        cap = p["start_len"] * cfg["max_extension_factor"]
        if nxt <= cap * (1 + 1e-12):
            extend.append((tid, nxt, reason))
        else:
            capped[tid] = (f"extension cap reached ({p['n_attempts']} attempt(s), "
                           f"next length {nxt} > {cfg['max_extension_factor']:g} x {p['start_len']})")
    return extend, capped


def write_extension(rep_dir, runs, extend, seed_base):
    attempt = runs[-1]["attempt_id"] + 1
    run_dir = os.path.join(rep_dir, f"run_{attempt:03d}")
    if os.path.exists(run_dir):
        raise ValueError(f"{run_dir} already exists")
    seed = derive_seed(seed_base, DOMAIN_PILOT, rep_index(rep_dir), attempt)
    used = {str(r["master_seed"]) for r in runs}
    if str(seed) in used:
        raise ValueError(f"derived pilot seed {seed} collides with an earlier attempt")
    base = runs[0]["pcfg"]
    T_of = runs[0]["summary"]
    cfg = {k: base[k] for k in ("L", "init", "q", "burnin_sweeps")}
    cfg.update({"master_seed": seed,
                "temperatures": [{"temperature_id": tid, "T": float(f"{T_of[tid]['T']:.6f}"),
                                  "sweeps": n} for tid, n, _ in sorted(extend)],
                "phase": "pilot", "output_dir": run_dir})
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "pilot_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    ext = {"attempt_id": attempt, "previous_attempt": runs[-1]["attempt_id"],
           "rep": rep_index(rep_dir), "seed_base": seed_base, "master_seed": seed,
           "seed_rule": "derive_seed(seed_base, domain=1 pilot, rep, attempt_id)",
           "temperatures": [{"temperature_id": tid, "sweeps": n, "reason": reason}
                            for tid, n, reason in sorted(extend)]}
    with open(os.path.join(run_dir, "extension.json"), "w") as f:
        json.dump(ext, f, indent=2)
        f.write("\n")
    return run_dir


def write_attempts_csv(rep_dir, runs):
    path = os.path.join(rep_dir, "pilot_attempts.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attempt_id", "temperature_id", "T", "master_seed", "threads", "burnin",
                    "pilot_sweeps", "task_seconds", "core_seconds", "max_rank_seconds", "reason"])
        for r in runs:
            for tid in sorted(r["summary"]):
                s = r["summary"][tid]
                reason = "initial" if r["attempt_id"] == 1 else r["ext_reasons"].get(tid, "")
                w.writerow([r["attempt_id"], tid, f"{s['T']:.6f}", r["master_seed"], r["threads"],
                            r["burnin"], len(r["series"][tid]), repr(s["task_seconds"]),
                            repr(r["threads"] * s["task_seconds"]), repr(s["max_rank_seconds"]),
                            reason])
    return path


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------
def collect(runs, cfg):
    """Per temperature: last attempt's diagnosis, cost per sweep, cumulative pilot cost."""
    per_temp = {}
    for tid in sorted(runs[0]["summary"]):
        having = [r for r in runs if tid in r["summary"]]
        last = having[-1]
        s = last["summary"][tid]
        x = last["series"][tid]
        if len(x) != s["sweeps"]:
            print(f"warning: {last['run_dir']}/T_id_{tid}.csv: read {len(x)} samples, "
                  f"summary.csv says {s['sweeps']}", file=sys.stderr)
        per_temp[tid] = {
            "T": s["T"], "x": x, "diag": diagnose(x, cfg), "attempt_id": last["attempt_id"],
            "n_attempts": len(having), "start_len": len(runs[0]["series"][tid]),
            "c": last["threads"] * s["task_seconds"] / (last["burnin"] + len(x)),
            "pilot_cost": sum(r["threads"] * r["summary"][tid]["task_seconds"] for r in having),
        }
    return per_temp


def build_rows(per_temp, capped):
    ids = sorted(per_temp)
    T = [per_temp[t]["T"] for t in ids]
    D = [per_temp[t]["diag"] for t in ids]
    v_ok = [d["v_status"] == "ok" for d in D]
    g_ok = [d["g_status"] == "ok" for d in D]
    v_used, g_used, notes = fill_fallback(T, [d["v_raw"] for d in D], v_ok,
                                          [d["g_ips"] for d in D], g_ok)
    rows = []
    for i, tid in enumerate(ids):
        p, d = per_temp[tid], D[i]
        fb = ""
        if notes[i]:
            fb = "; ".join(notes[i] + [f"cause: {'; '.join(d['reasons'])}", capped.get(tid, "")])
            fb = fb.rstrip("; ")
        rows.append({
            "temperature_id": tid, "T": f"{p['T']:.6f}", "attempt_id": p["attempt_id"],
            "n_pilot": d["n_pilot"], "v_raw": _fmt(d["v_raw"]), "v": _fmt(v_used[i]),
            "g_ips": _fmt(d["g_ips"]), "g_sokal": _fmt(d["g_sokal"]),
            "ips_lag": "" if d["ips_lag"] is None else d["ips_lag"],
            "sokal_window": "" if d["sokal_window"] is None else d["sokal_window"],
            "g_raw": _fmt(d["g_ips"]), "g": _fmt(g_used[i]),
            "c": _fmt(p["c"]), "cost_method": "approx_task_seconds",
            "pilot_cost": _fmt(p["pilot_cost"]),
            "status": "ok" if v_ok[i] and g_ok[i] else "unreliable",
            "v_status": d["v_status"], "g_status": d["g_status"],
            "extension_count": p["n_attempts"] - 1, "fallback_reason": fb,
        })
    return rows


def _fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return repr(float(v))


def print_report(per_temp):
    print(f"{'id':>3} {'T':>6} {'att':>3} {'n':>7} {'v_raw':>10} {'g_ips':>9} {'g_sokal':>9} "
          f"{'lag':>5} {'W':>5} {'disagr':>7} {'c[core-s/sweep]':>16} {'v/g status':>22}")
    for tid, p in sorted(per_temp.items()):
        d = p["diag"]
        print(f"{tid:>3} {p['T']:>6.3f} {p['attempt_id']:>3} {d['n_pilot']:>7} {d['v_raw']:>10.3e} "
              f"{d['g_ips']:>9.2f} {d['g_sokal']:>9.2f} {str(d['ips_lag'] or ''):>5} "
              f"{str(d['sokal_window'] or ''):>5} {d['disagreement']:>7.3f} {p['c']:>16.3e} "
              f"{d['v_status'] + '/' + d['g_status']:>22}")
        for reason in d["reasons"]:
            print(f"      - {reason}")
    print("\nBlocked SE curve of mean(abs_m) (diagnostic only; plateau should approach sqrt(g*v/n))")
    for tid, p in sorted(per_temp.items()):
        d, x = p["diag"], p["x"]
        if len(x) < 20:
            continue
        ref = math.sqrt(max(d["g_ips"], 1.0) * d["v_raw"] / len(x)) \
            if math.isfinite(d["g_ips"]) and d["v_status"] == "ok" else float("nan")
        pts = "  ".join(f"{bl}:{se:.2e}" for _, bl, se in blocked_se_curve(x))
        print(f"  id {tid} T={p['T']:.3f} sqrt(gv/n)={ref:.2e} | block_len:SE  {pts}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="replicate directory results/pilot/rep_<k>")
    ap.add_argument("--config", default="configs/diagnostics.json")
    ap.add_argument("--seed-base", type=int, default=2026, help="seed base for extension attempts")
    ap.add_argument("--no-extend", action="store_true",
                    help="do not generate extensions; apply the fallback now")
    ap.add_argument("--check-cap", action="store_true",
                    help="only run the static worst-case cap check and exit")
    ap.add_argument("--budget-min", type=float, help="smallest budget level (core-seconds)")
    ap.add_argument("--n-min", type=int, help="production minimum sweeps per temperature")
    ap.add_argument("--prod-burnin", type=int, default=None,
                    help="production burn-in (default: pilot burn-in)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    rep_dir = resolve_rep_dir(args.input)
    runs = load_attempts(rep_dir)

    if args.check_cap:
        if args.budget_min is None or args.n_min is None:
            raise ValueError("--check-cap needs --budget-min and --n-min")
        r = check_cap(runs, cfg, args.budget_min, args.n_min, args.prod_burnin)
        print(f"worst-case pilot cost (all temperatures to x{cfg['max_extension_factor']:g}): "
              f"{r['worst_case_pilot_cost']:.4f} core-s")
        print(f"production minimum sum c_i*(burnin + n_min):              {r['production_minimum']:.4f} core-s")
        print(f"total {r['total']:.4f} vs smallest budget {r['budget_min']:.4f}: "
              f"{'OK' if r['ok'] else 'EXCEEDS BUDGET - lower the cap or raise the budget'}")
        return 0 if r["ok"] else 1

    per_temp = collect(runs, cfg)
    print_report(per_temp)
    attempts_csv = write_attempts_csv(rep_dir, runs)
    extend, capped = plan_extension(per_temp, cfg, args.no_extend)
    out_csv = os.path.join(rep_dir, "pilot_diagnostics.csv")

    if extend:
        run_dir = write_extension(rep_dir, runs, extend, args.seed_base)
        if os.path.exists(out_csv):
            os.replace(out_csv, os.path.join(rep_dir, "pilot_diagnostics.superseded.csv"))
            print(f"\nrenamed stale {out_csv} -> pilot_diagnostics.superseded.csv")
        print(f"\nEXTENSION PENDING: {len(extend)} temperature(s) -> {run_dir}")
        for tid, n, reason in sorted(extend):
            print(f"  id {tid}: {n} sweeps ({reason})")
        print(f"Run (same threads as before: {runs[0]['threads']}):\n  "
              + run_command(run_dir).replace("<threads>", str(runs[0]["threads"])))
        print(f"then rerun: python3 scripts/diagnostics.py --input {rep_dir}")
        print(f"wrote {attempts_csv}")
        return 0

    rows = build_rows(per_temp, capped)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    cfg_copy = dict(cfg)
    cfg_copy.update({"_source": args.config, "_input": rep_dir,
                     "_attempts": [r["attempt_id"] for r in runs], "_no_extend": args.no_extend})
    with open(os.path.join(rep_dir, "pilot_diagnostics_config.json"), "w") as f:
        json.dump(cfg_copy, f, indent=2)
        f.write("\n")
    nfb = sum(1 for r in rows if r["fallback_reason"])
    print(f"\nwrote {out_csv} ({len(rows)} temperatures, {nfb} with fallback) and {attempts_csv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
