#!/usr/bin/env python3
"""Step 3 validation: Monte Carlo serial sampler vs. exact enumeration (L=4).

For each production CSV (columns T,chain_id,sweep,abs_m,e) it computes the mean
|m| and e with a blocked standard error (to account for autocorrelation, which
Step 6 will treat properly), then checks each against the exact value. A point
"passes" if |MC - exact| < 3 * blocked_SE for both observables.

Usage:
    python3 validate_serial.py --exact results/exact_L4.csv \
                               --production results/val_L4/*.csv
"""
import argparse
import glob
import csv
import numpy as np


def blocked_se(x, n_blocks=20):
    x = np.asarray(x, dtype=float)
    n = len(x) - (len(x) % n_blocks)
    if n < n_blocks:
        return float("nan")
    blocks = x[:n].reshape(n_blocks, -1).mean(axis=1)
    return float(blocks.std(ddof=1) / np.sqrt(n_blocks))


def load_exact(path):
    table = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            table[round(float(row["T"]), 6)] = (
                float(row["abs_m_exact"]), float(row["e_exact"]))
    return table


def load_production(path):
    T = None
    abs_m, e = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            T = float(row["T"])
            abs_m.append(float(row["abs_m"]))
            e.append(float(row["e"]))
    return T, np.array(abs_m), np.array(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", required=True)
    ap.add_argument("--production", nargs="+", required=True)
    ap.add_argument("--sigma", type=float, default=3.0)
    args = ap.parse_args()

    files = []
    for p in args.production:
        files.extend(sorted(glob.glob(p)))
    exact = load_exact(args.exact)

    hdr = f"{'T':>7} {'<|m|>MC':>11} {'exact':>11} {'z':>6}   {'<e>MC':>11} {'exact':>11} {'z':>6}  status"
    print(hdr)
    print("-" * len(hdr))
    all_ok = True
    for path in files:
        T, am, e = load_production(path)
        key = round(T, 6)
        if key not in exact:
            print(f"{T:>7.3f}  (no exact reference)")
            continue
        am_ref, e_ref = exact[key]
        am_mean, e_mean = am.mean(), e.mean()
        am_se, e_se = blocked_se(am), blocked_se(e)
        z_am = abs(am_mean - am_ref) / am_se if am_se > 0 else float("inf")
        z_e = abs(e_mean - e_ref) / e_se if e_se > 0 else float("inf")
        ok = (z_am < args.sigma) and (z_e < args.sigma)
        all_ok &= ok
        print(f"{T:>7.3f} {am_mean:>11.6f} {am_ref:>11.6f} {z_am:>6.2f}   "
              f"{e_mean:>11.6f} {e_ref:>11.6f} {z_e:>6.2f}  {'PASS' if ok else 'FAIL'}")

    print("\n" + ("ALL POINTS PASS" if all_ok else "SOME POINTS FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
