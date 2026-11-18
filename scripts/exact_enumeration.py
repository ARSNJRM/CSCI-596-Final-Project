#!/usr/bin/env python3
"""Step 3: exact thermal averages for the small Ising lattice by brute force.

Enumerates all 2^(L*L) spin configurations and computes the exact Boltzmann
average of the primary observables, using the SAME conventions as the C++ core:
  * H = -sum_{x,y} s(x,y) * ( s(x+1,y) + s(x,y+1) )   with periodic boundaries
  * abs_m = |M| / N,   e = H / N
A constant H_min is subtracted inside the exponential for numerical stability;
it cancels after normalization and does not change the averages.

Only feasible for L = 4 (65,536 states). This is the ground-truth reference the
Monte Carlo sampler is validated against, and the L=4 reference curve in Step 9.

Usage:
    python3 exact_enumeration.py --L 4 --temps 1.5 2.27 3.5
    python3 exact_enumeration.py --L 4 --grid        # the 9-point project grid
"""
import argparse
import numpy as np

PROJECT_GRID = [1.5, 1.9, 2.1, 2.2, 2.27, 2.35, 2.5, 2.9, 3.5]


def enumerate_states(L):
    N = L * L
    if N > 24:
        raise ValueError(f"L={L} has 2^{N} states; exact enumeration is L=4 only")
    states = np.arange(2 ** N, dtype=np.uint64)
    bits = ((states[:, None] >> np.arange(N, dtype=np.uint64)) & 1).astype(np.int8)
    spins = (2 * bits - 1).reshape(-1, L, L)      # [state, y, x], values +/-1
    right = np.roll(spins, -1, axis=2)            # s(x+1, y)
    down = np.roll(spins, -1, axis=1)             # s(x, y+1)
    E = -np.sum(spins * (right + down), axis=(1, 2)).astype(np.float64)
    M = np.sum(spins, axis=(1, 2)).astype(np.float64)
    return E, np.abs(M), N


def exact_averages(E, absM, N, T):
    Emin = E.min()
    w = np.exp(-(E - Emin) / T)                   # shift for stability; cancels
    Z = w.sum()
    abs_m = float((w * (absM / N)).sum() / Z)
    e = float((w * (E / N)).sum() / Z)
    return abs_m, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--temps", type=float, nargs="*", default=None)
    ap.add_argument("--grid", action="store_true",
                    help="use the 9-point project temperature grid")
    ap.add_argument("--out", type=str, default=None, help="optional CSV output path")
    args = ap.parse_args()

    temps = PROJECT_GRID if args.grid else (args.temps or [1.5, 2.27, 3.5])
    E, absM, N = enumerate_states(args.L)

    rows = [("T", "abs_m_exact", "e_exact")]
    print(f"# exact enumeration, L={args.L}, N={N}, states={2**N}")
    print(f"{'T':>7}  {'<|m|>':>12}  {'<e>':>12}")
    for T in temps:
        abs_m, e = exact_averages(E, absM, N, T)
        print(f"{T:>7.3f}  {abs_m:>12.8f}  {e:>12.8f}")
        rows.append((f"{T:.6f}", f"{abs_m:.8f}", f"{e:.8f}"))

    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(",".join(map(str, r)) + "\n")
        print(f"# wrote {args.out}")


if __name__ == "__main__":
    main()
