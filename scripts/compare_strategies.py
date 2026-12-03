#!/usr/bin/env python3
"""Step 9: compare frozen repeated runs against one independent finite-L reference.

Consumes cached statistics and reconciled Slurm costs, never long raw chains.
Incomplete designs and cost mismatches are retained and explicitly marked.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analyze_experiment import reference_table
from run_experiment import STRATEGIES, save


def mean_se(values):
    x = np.asarray(values, dtype=float)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError('need finite observations')
    return float(x.mean()), float(x.std(ddof=1)/math.sqrt(len(x))) if len(x)>1 else None


def signature(cfg):
    keys = ('study_id', 'base', 'ranks', 'threads', 'seed_base', 'n_min', 'n_max',
            'calibration_sweeps', 'cost_relative_tolerance',
            'blocking_relative_tolerance', 'budget_reserve_map')
    selected = {k:cfg.get(k) for k in keys}
    if not cfg.get('budget_reserve_map'):
        selected['common_overhead_reserve_core_seconds']=cfg.get('common_overhead_reserve_core_seconds')
    selected['base'] = dict(selected['base'])
    selected['base']['temperatures'] = sorted(selected['base']['temperatures'],
                                             key=lambda t:t['temperature_id'])
    return json.dumps(selected, sort_keys=True)


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_sensitivity(points, reference, alternatives=(), max_reference_fraction=0.5):
    """Keep the primary estimate fixed; expose dependence on reference noise.

    The reference contribution to a difference of MSEs is linear, conditional
    on the production means. Its SD assumes independent reference errors across
    temperatures and uses the measured reference SEs. This is a diagnostic,
    not a confidence interval or an equivalence/superiority test.
    """
    if not math.isfinite(max_reference_fraction) or max_reference_fraction <= 0:
        raise ValueError('reference precision fraction must be positive')
    primary = json.loads(Path(reference).read_text())
    grid = {r['temperature_id']: r['T'] for r in primary['temperatures']}
    views = []
    for label, path in [('primary', reference)] + list(alternatives):
        ref = json.loads(Path(path).read_text())
        if ref.get('validated') is not True or ref['L'] != primary['L']:
            raise ValueError('sensitivity references must be validated and match L')
        rows = {r['temperature_id']: r for r in ref['temperatures']}
        if len(rows) != len(ref['temperatures']) or {i:r['T'] for i,r in rows.items()} != grid:
            raise ValueError('sensitivity reference grid differs')
        views.append((label, rows))
        for group in ('length_0', 'rand', 'up'):
            if ref.get('checks'):
                subset = {i: dict(T=grid[i], abs_m=ref['checks'][str(i)]['abs_m']['groups'][group]['mean'],
                                  se=ref['checks'][str(i)]['abs_m']['groups'][group]['se']) for i in grid}
                views.append((f'{label}/{group}', subset))
    if len({label for label,_ in views}) != len(views):
        raise ValueError('reference labels must be unique')
    results = []
    for label, ref in views:
        if any(not math.isfinite(r['abs_m']) or not 0 <= r['abs_m'] <= 1
               or r['se'] is None or not math.isfinite(r['se']) or r['se'] < 0 for r in ref.values()):
            raise ValueError('invalid sensitivity reference mean/SE')
        for budget in sorted({p['budget'] for p in points}):
            grouped = defaultdict(dict)
            for p in points:
                if p['budget'] == budget:
                    grouped[(p['rep'],p['strategy'])][p['temperature_id']] = p['abs_m']
            if any(set(xs) != set(grid) for xs in grouped.values()):
                raise ValueError('incomplete sensitivity grid')
            mse = {key:float(np.mean([(x-ref[i]['abs_m'])**2 for i,x in xs.items()]))
                   for key,xs in grouped.items()}
            summaries = {s:mean_se([v for (rep,strategy),v in mse.items() if strategy==s])[0]
                         for s in STRATEGIES}
            for s in STRATEGIES:
                if s == 'uniform': continue
                reps = sorted(rep for rep,strategy in mse if strategy==s)
                delta,se = mean_se([mse[(rep,s)]-mse[(rep,'uniform')] for rep in reps])
                reference_variance = 0.0
                for i in grid:
                    gap = float(np.mean([grouped[(rep,s)][i]-grouped[(rep,'uniform')][i] for rep in reps]))
                    reference_variance += (2*gap*ref[i]['se']/len(grid))**2
                ref_sd = math.sqrt(reference_variance)
                sufficient = se is not None and se > 0 and ref_sd <= max_reference_fraction*se
                results.append(dict(reference=label,budget=budget,strategy=s,mse_means=summaries,
                    reduction_vs_uniform_percent=100*(1-summaries[s]/summaries['uniform'])
                        if summaries['uniform']>0 else None,
                    paired_mse_difference_vs_uniform=delta,paired_difference_se=se,
                    shared_reference_sd_of_difference=ref_sd,reference_precision_sufficient=sufficient))
    return dict(primary_reference_sha256=hashlib.sha256(Path(reference).read_bytes()).hexdigest(),
        max_reference_sd_fraction_of_paired_se=max_reference_fraction,
        precision_rule='reference SD <= fixed fraction of between-repeat paired SE; diagnostic only',
        assumptions='independent reference errors across temperatures; estimated SEs; production means held fixed',
        limitation='subgroups are sensitivity checks, not independent repetitions of the study; no reference selected by ranking',
        comparisons=results)


def compare(inputs, reference, out, repeats=5, budgets=2, sensitivity_references=()):
    if repeats < 2 or budgets < 1:
        raise ValueError('need at least two independent repeats and one budget')
    records, points = [], []
    seen, seeds, expected_signature, expected_code = set(), {}, None, None
    ref_bytes = Path(reference).read_bytes()
    ref_floor = None
    reference_rows = None
    for directory in inputs:
        root = Path(directory).resolve()
        manifest = json.loads((root/'manifest.json').read_text())
        if manifest['status'] != 'production_complete':
            raise ValueError(f'{root}: production not complete')
        cfg = manifest['config']
        if not cfg.get('study_id'):
            raise ValueError('runs need a predeclared study_id; developmental runs are not formal repeats')
        current = signature(cfg)
        if expected_signature is not None and current != expected_signature:
            raise ValueError('physics, grid, sampling settings or hardware layout differ across runs')
        expected_signature = current
        # Sampling/analysis/diagnostic code must be the same for pooled runs.
        code = []
        for name in ('run_experiment.py','analyze_experiment.py','diagnostics.py',
                     'allocate_budget.py','reconcile_job_cost.py','diagnostics.json','commit.txt'):
            code.append(hashlib.sha256((root/'source'/name).read_bytes()).hexdigest())
        if expected_code is not None and code != expected_code:
            raise ValueError('source snapshots differ; do not pool developmental versions')
        expected_code = code
        budget, rep = float(cfg['budget_total']), int(manifest['rep'])
        if cfg.get('budget_reserve_map') and cfg['common_overhead_reserve_core_seconds'] != cfg['budget_reserve_map'][f'{budget:g}']:
            raise ValueError('common overhead reserve differs from the frozen budget map')
        if not math.isfinite(budget) or budget <= 0 or rep < 1 or (budget,rep) in seen:
            raise ValueError('invalid budget/repeat or duplicate (budget, repeat)')
        seen.add((budget,rep))
        manifest['_root'] = str(root)
        ref = reference_table(reference, manifest)
        for _, alternative in sensitivity_references:
            reference_table(alternative, manifest)
        reference_rows = ref
        ref_floor = float(np.mean([r['se']**2 for r in ref.values()]))
        job_cost = json.loads((root/'job_cost.json').read_text())
        with (root/'analysis'/'magnetization.csv').open() as stream:
            cached = list(csv.DictReader(stream))
        grid = {t['temperature_id']:t['T'] for t in cfg['base']['temperatures']}
        frozen = json.loads((root/'frozen_plans.json').read_text())
        if len(cached) != len(grid)*3:
            raise ValueError('cached statistics have missing or extra rows')
        for s in STRATEGIES:
            path = root/'plans'/f'{s}.json'
            if hashlib.sha256(path.read_bytes()).hexdigest() != frozen['sha256'][s]:
                raise ValueError('frozen production plan hash mismatch')
            plan = json.loads(path.read_text())
            seed = int(plan['master_seed'])
            # Reuse across budgets is allowed only within the same rep/strategy.
            if seed in seeds and seeds[seed] != (rep,s):
                raise ValueError('production seed reused across independent repeats or strategies')
            seeds[seed] = (rep,s)
            subset = [r for r in cached if r['strategy']==s]
            by_id = {int(r['temperature_id']):r for r in subset}
            if len(by_id) != len(subset) or set(by_id) != set(grid):
                raise ValueError('cached statistics IDs differ from the frozen grid')
            planned = {t['temperature_id']:t for t in plan['temperatures']}
            errors, stable = [], True
            for tid,T in sorted(grid.items()):
                row = by_id[tid]
                value = float(row['abs_m'])
                if (not math.isfinite(value) or not 0 <= value <= 1
                        or abs(float(row['T'])-T)>5e-7
                        or int(row['sweeps']) != planned[tid]['sweeps']):
                    raise ValueError('invalid cached mean, temperature or sample count')
                stable = stable and row['stable'].lower()=='true'
                errors.append((value-ref[tid]['abs_m'])**2)
                points.append(dict(budget=budget, rep=rep, strategy=s,
                                   temperature_id=tid,T=T,abs_m=value))
            cost = float(job_cost['actual_core_seconds'][s])
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError('invalid reconciled policy cost')
            matched = abs(cost/budget-1) <= cfg['cost_relative_tolerance']
            records.append(dict(budget=budget, rep=rep, strategy=s,
                                mse=float(np.mean(errors)), actual_core_seconds=cost,
                                cost_matched=matched, all_uncertainties_stable=stable,
                                input=str(root)))
    if not records:
        raise ValueError('no input runs')
    grouped = defaultdict(list)
    for row in records:
        grouped[(row['budget'],row['strategy'])].append(row)
    budget_values = sorted({r['budget'] for r in records})
    rep_sets = [{rep for B,rep in seen if B==b} for b in budget_values]
    complete = (len(budget_values)==budgets and all(len(r)==repeats for r in rep_sets)
                and all(r==rep_sets[0] for r in rep_sets))
    summaries = []
    for (budget,s),rows in sorted(grouped.items()):
        mse,mse_se = mean_se([r['mse'] for r in rows])
        cost,cost_se = mean_se([r['actual_core_seconds'] for r in rows])
        baseline = {r['rep']:r['mse'] for r in grouped[(budget,'uniform')]}
        delta,delta_se = mean_se([r['mse']-baseline[r['rep']] for r in rows])
        summaries.append(dict(budget=budget,strategy=s,repeats=len(rows),mse_mean=mse,
             mse_between_repeat_se=mse_se,actual_core_seconds_mean=cost,
             cost_between_repeat_se=cost_se,all_costs_matched=all(r['cost_matched'] for r in rows),
             paired_mse_difference_vs_uniform=delta,paired_difference_se=delta_se))
    out = Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'reference.json').write_bytes(ref_bytes)
    write_csv(out/'runs.csv',records)
    write_csv(out/'summary.csv',summaries)
    sensitivity = reference_sensitivity(points, reference, sensitivity_references)
    save(out/'reference_sensitivity.json', sensitivity)
    save(out/'comparison.json',dict(expected_repeats=repeats,expected_budgets=budgets,
         design_complete=complete,all_costs_matched=all(r['cost_matched'] for r in records),
         all_uncertainties_stable=all(r['all_uncertainties_stable'] for r in records),
         reference_sha256=hashlib.sha256(ref_bytes).hexdigest(),reference_noise_floor=ref_floor,
         reference_noise_note='mean estimated reference SE squared; not a hard lower bound on observed MSE',
         reference_precision_sufficient=all(r['reference_precision_sufficient'] for r in sensitivity['comparisons']
                                          if r['reference']=='primary'),
         reference_independence='declared; supplied seeds checked against every run',
         uncertainty='mean +/- between-repeat standard error conditional on the shared reference; not a 95% confidence interval',
         cross_budget_note='same repeat may reuse seeds across budgets; budgets are correlated',
         retained_mismatches=True,source_snapshot_sha256=expected_code,
         analysis_source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                for name in ('compare_strategies.py','analyze_experiment.py')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for s in STRATEGIES:
        rows=sorted((r for r in summaries if r['strategy']==s),key=lambda r:r['budget'])
        ax.errorbar([r['actual_core_seconds_mean'] for r in rows],[r['mse_mean'] for r in rows],
                    xerr=[r['cost_between_repeat_se'] or 0 for r in rows],
                    yerr=[r['mse_between_repeat_se'] or 0 for r in rows],marker='o',label=s,capsize=3)
    ax.set(xlabel='Full reconciled policy core-seconds',ylabel='MSE (mean +/- between-repeat SE)',
           title='Step 9 strategy comparison' if complete else 'Incomplete design: exploratory comparison')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'mse_cost.png',dpi=180); plt.close(fig)
    for budget in budget_values:
        fig,ax=plt.subplots()
        for s in STRATEGIES:
            ts=sorted({p['T'] for p in points if p['budget']==budget})
            stats=[mean_se([p['abs_m'] for p in points if p['budget']==budget
                            and p['strategy']==s and p['T']==T]) for T in ts]
            ax.errorbar(ts,[x[0] for x in stats],yerr=[x[1] or 0 for x in stats],
                        marker='o',label=s,capsize=3)
        ref=sorted(reference_rows.values(),key=lambda r:r['T'])
        ax.errorbar([r['T'] for r in ref],[r['abs_m'] for r in ref],yerr=[r['se'] for r in ref],
                    color='black',linestyle='--',label='independent reference')
        ax.set(xlabel='Temperature',ylabel='Mean |m| (+/- between-repeat SE)',title=f'Budget {budget:g} core-s')
        ax.legend(); fig.tight_layout(); fig.savefig(out/f'magnetization_B{budget:g}.png',dpi=180); plt.close(fig)
    print(f'Step 9 comparison: {out}; design_complete={complete}')
    return summaries


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--reference',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--expected-repeats',type=int,default=5)
    ap.add_argument('--expected-budgets',type=int,default=2)
    ap.add_argument('--sensitivity-reference', action='append', default=[], metavar='LABEL=PATH')
    ap.add_argument('inputs',nargs='+')
    args=ap.parse_args(argv)
    alternatives = [value.split('=',1) for value in args.sensitivity_reference]
    if any(len(pair)!=2 or not pair[0] or not pair[1] for pair in alternatives):
        ap.error('--sensitivity-reference requires LABEL=PATH')
    compare(args.inputs,args.reference,args.out,args.expected_repeats,args.expected_budgets,alternatives)


if __name__=='__main__':
    main()
