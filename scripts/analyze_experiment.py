#!/usr/bin/env python3
"""Analyze a completed D run, with optional independent finite-L reference.

The blocking plateau is a fixed heuristic: at least three doubling block sizes,
all >= 10*tau_int, at least 20 blocks each, last-three SE spread <= tolerance.
Unstable estimates are retained and labeled; no samples are selected by outcome.
"""
import argparse
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np

from diagnostics import autocorr, ips
from run_experiment import STRATEGIES, save


def load_observables(path, temperature):
    """Stream CSV into compact arrays instead of retaining millions of strings."""
    def values():
        with Path(path).open() as stream:
            for i,row in enumerate(csv.DictReader(stream)):
                m,e=float(row['abs_m']),float(row['e'])
                T=float(row['T'])
                if (int(row['sweep'])!=i or int(row['chain_id'])!=0
                        or not math.isfinite(T) or abs(T-temperature)>5e-7
                        or not math.isfinite(m) or not 0<=m<=1
                        or not math.isfinite(e) or not -2<=e<=2):
                    raise ValueError(f'{path}: invalid sample {i}')
                yield m,e
    data=np.fromiter(values(),dtype=[('abs_m','f8'),('e','f8')])
    if not len(data):
        raise ValueError(f'{path}: no samples')
    return {name:data[name] for name in ('abs_m','e')}


def load_series(path, temperature):
    return load_observables(path,temperature)['abs_m']


def statistics(x, tolerance=0.2):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError('statistics requires at least two finite samples')
    variance = float(np.var(x, ddof=1))
    if variance == 0:
        return dict(mean=float(x.mean()), variance=0.0, g=None, se=None,
                    stable=False, reason='constant_series', blocks=[])
    raw_g, _, truncated = ips(autocorr(x))
    if not math.isfinite(raw_g) or not truncated:
        return dict(mean=float(x.mean()), variance=variance, g=None, se=None,
                    stable=False, reason='unresolved_autocorrelation', blocks=[])
    g = max(1.0, raw_g)
    length = max(1, math.ceil(5 * g))
    points = []
    while len(x) // length >= 20:
        count = len(x) // length
        means = x[:count * length].reshape(count, length).mean(axis=1)
        points.append(dict(block_length=length, blocks=count,
                           discarded=len(x) - count * length,
                           se=float(means.std(ddof=1) / math.sqrt(count))))
        length *= 2
    tail = [p['se'] for p in points[-3:]]
    stable = len(tail) == 3 and max(tail) > 0 and (max(tail)-min(tail))/max(tail) <= tolerance
    return dict(mean=float(x.mean()), variance=variance, g=g,
                se=points[-1]['se'] if points else None, stable=stable,
                reason='plateau_heuristic_pass' if stable else 'insufficient_or_nonflat_blocks', blocks=points)


def reference_table(path, manifest):
    if path is None:
        return None
    ref = json.loads(Path(path).read_text())
    if ref.get('validated') is not True:
        raise ValueError('reference checks must pass before analysis')
    reference_seeds = ref.get('master_seeds', [])
    if (not reference_seeds or len(set(reference_seeds)) != len(reference_seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in reference_seeds)):
        raise ValueError('reference needs unique recorded integer master seeds')
    if ref['L'] != manifest['config']['base']['L'] or ref.get('independent') is not True:
        raise ValueError('reference must declare independence and match finite lattice L')
    table = {int(row['temperature_id']): row for row in ref['temperatures']}
    grid = manifest['config']['base']['temperatures']
    if len(table) != len(ref['temperatures']) or set(table) != {t['temperature_id'] for t in grid}:
        raise ValueError('reference grid IDs must match exactly')
    root = Path(manifest['_root'])
    configs = [p for p in root.glob('plans/*.json') if not p.name.endswith('_allocation.json')]
    configs += list(root.glob('pilot/rep_*/run_*/pilot_config.json'))
    configs += [root / 'calibration.json']
    used_seeds = {json.loads(p.read_text())['master_seed'] for p in configs}
    if used_seeds & set(ref.get('master_seeds', [])):
        raise ValueError('reference and production seeds overlap')
    for t in grid:
        r = table[t['temperature_id']]
        if (abs(r['T']-t['T']) > 5e-7 or not math.isfinite(r['abs_m'])
                or not 0 <= r['abs_m'] <= 1 or not math.isfinite(r['se']) or r['se'] < 0):
            raise ValueError('invalid reference temperature/mean/SE')
    return table


def refresh_costs(root, destination=None):
    """Update accounting using cached statistics; never reread long chains."""
    cost = json.loads((root / 'job_cost.json').read_text())
    source = root / 'analysis'
    metrics = json.loads((source / 'metrics.json').read_text())
    out = Path(destination).resolve() if destination else root / 'analysis_reconciled'
    for row in metrics['metrics']:
        s = row['strategy']
        row['actual_core_seconds'] = cost['actual_core_seconds'][s]
        row['cost_matched'] = cost['cost_matched'][s]
    metrics['cost_scope'] = 'full Slurm allocation(s); common outside-controller costs fully charged to each policy'
    metrics['physical_workflow_core_seconds'] = cost.get('physical_workflow_core_seconds',
                                                        cost['physical_job_core_seconds'])
    shutil.copytree(source, out)
    save(out / 'metrics.json', metrics)
    if any(row.get('mse') is not None for row in metrics['metrics']):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for row in metrics['metrics']:
            ax.scatter(row['actual_core_seconds'], row['mse'], label=row['strategy'])
        ax.set(xlabel='Measured policy core-seconds', ylabel='MSE vs finite-L reference',
               title='One repeat; unmatched costs retained')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'mse_cost.png', dpi=180)
        plt.close(fig)
    print(f'D cached-statistics cost refresh complete: {out}')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', help='new report directory; existing reports are never overwritten')
    ap.add_argument('--refresh-costs', action='store_true',
                    help='refresh analysis/ from reconciled costs without rereading samples')
    ap.add_argument('--reference', help='independent finite-L reference JSON; no MSE without it')
    args = ap.parse_args(argv)
    root = Path(args.input).resolve()
    if args.refresh_costs:
        if args.reference:
            raise ValueError('cost refresh uses the existing analysis/ statistics and reference')
        return refresh_costs(root, args.out)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['status'] != 'production_complete':
        raise ValueError('production is not complete')
    manifest['_root'] = str(root)
    reconciled = root / 'job_cost.json'
    if reconciled.exists():
        job_cost = json.loads(reconciled.read_text())
        manifest.update(actual_core_seconds=job_cost['actual_core_seconds'],
                        cost_matched=job_cost['cost_matched'],
                        cost_scope='Slurm allocation reconciled; full common setup/reporting charged to each policy')
    reference = reference_table(args.reference, manifest)
    out = (Path(args.out).resolve() if args.out else
           root / (('analysis_reference' if reference is not None else 'analysis')
                   + ('_reconciled' if reconciled.exists() else '')))
    out.mkdir(exist_ok=False)
    if reference is not None:
        save(out / 'reference.json', json.loads(Path(args.reference).read_text()))
    rows, details, metrics = [], {}, []
    for strategy in STRATEGIES:
        plan = json.loads((root / 'plans' / f'{strategy}.json').read_text())
        # Archived plans retain their original remote absolute paths and hashes.
        # Resolve the portable run layout without editing the frozen plan.
        series_root = root / 'production' / strategy
        if not series_root.is_dir():
            series_root = Path(plan['output_dir'])
        details[strategy] = {}
        errors = []
        for t in plan['temperatures']:
            tid, T = t['temperature_id'], t['T']
            series = load_series(series_root / f'T_id_{tid}.csv', T)
            if len(series) != t['sweeps']:
                raise ValueError('production sample count differs from frozen plan')
            result = statistics(series, manifest['config']['blocking_relative_tolerance'])
            details[strategy][str(tid)] = result
            row = dict(strategy=strategy, temperature_id=tid, T=T, sweeps=len(series),
                       abs_m=result['mean'], se=result['se'], g=result['g'],
                       stable=result['stable'], uncertainty_status=result['reason'])
            if reference is not None:
                r = reference[tid]
                row.update(reference_abs_m=r['abs_m'], reference_se=r['se'],
                           squared_error=(result['mean']-r['abs_m'])**2)
                errors.append(row['squared_error'])
            rows.append(row)
        metrics.append(dict(strategy=strategy, rep=manifest['rep'],
                            actual_core_seconds=manifest['actual_core_seconds'][strategy],
                            cost_matched=manifest['cost_matched'][strategy],
                            mse=float(np.mean(errors)) if errors else None,
                            reference_noise_floor=float(np.mean([r['se']**2 for r in reference.values()]))
                            if reference else None))
    with (out / 'magnetization.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / 'blocking.json', details)
    save(out / 'metrics.json', dict(metrics=metrics, independent_repeats=1,
         reference_available=reference is not None,
         limitation='single-repeat development output; no across-repeat confidence intervals',
         cost_scope=manifest['cost_scope']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    for s in STRATEGIES:
        subset = sorted((r for r in rows if r['strategy'] == s), key=lambda r: r['T'])
        ax.errorbar([r['T'] for r in subset], [r['abs_m'] for r in subset],
                    yerr=[r['se'] or 0 for r in subset], marker='o', label=s, capsize=3)
        unstable = [r for r in subset if not r['stable']]
        ax.scatter([r['T'] for r in unstable], [r['abs_m'] for r in unstable],
                   marker='x', color='black', zorder=4)
    if reference is not None:
        ref = sorted(reference.values(), key=lambda r: r['T'])
        ax.errorbar([r['T'] for r in ref], [r['abs_m'] for r in ref],
                    yerr=[r['se'] for r in ref], color='black', linestyle='--', label='reference')
    ax.set(xlabel='Temperature', ylabel='Mean |m|',
           title=f"L={manifest['config']['base']['L']}: development run (x = unstable SE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'magnetization.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots()
    for s in STRATEGIES:
        plan = json.loads((root / 'plans' / f'{s}.json').read_text())
        ts = sorted(plan['temperatures'], key=lambda t: t['T'])
        ax.plot([t['T'] for t in ts], [t['sweeps'] for t in ts], 'o-', label=s)
    ax.set(xlabel='Temperature', ylabel='Frozen production sweeps', title='D allocation diagnostic')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'allocation.png', dpi=180)
    plt.close(fig)
    if reference is not None:
        fig, ax = plt.subplots()
        for metric in metrics:
            ax.scatter(metric['actual_core_seconds'], metric['mse'], label=metric['strategy'])
        ax.set(xlabel='Measured policy core-seconds' + ('' if reconciled.exists() else ' (controller scope)'), ylabel='MSE vs finite-L reference',
               title='One repeat; unmatched costs retained')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'mse_cost.png', dpi=180)
        plt.close(fig)
    print(f'D analysis complete: {out}; reference_available={reference is not None}')
    return 0


if __name__ == '__main__':
    main()
