#!/usr/bin/env python3
"""D development runner: calibration -> pilot/extension -> frozen plans -> production.

One budget and independent replicate per invocation. A new output directory is
mandatory. Planning uses C's allocation solver, with a static-rank makespan
feasibility check. This is a heuristic for a makespan constraint, not its exact
optimum. All realized costs use reserved CPUs times elapsed wall time.
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

import allocate_budget as ab
from diagnostics import read_metadata
from make_pilot import make_pilot_config

HERE = Path(__file__).resolve().parent
STRATEGIES = ab.STRATEGIES
ADAPTIVE = ('variance', 'aware')


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


class Ledger:
    """Non-overlapping stage intervals plus intervening controller time.

Charges are counterfactual per-policy costs: a shared pilot is physically run
once, but fully charged to each adaptive strategy. Physical totals count once.
"""
    def __init__(self, root, cores):
        self.path = Path(root) / 'cost_ledger.jsonl'
        self.cores = cores
        self.entries = []
        self.start = self.cursor = time.perf_counter()
        self.previous = list(STRATEGIES)

    def record(self, name, owners, start, end, status='ok'):
        entry = dict(stage=name, charged_to=list(owners), reserved_cpus=self.cores,
                     start_seconds=start-self.start, end_seconds=end-self.start,
                     wall_seconds=end-start, core_seconds=(end-start)*self.cores,
                     status=status)
        self.entries.append(entry)
        with self.path.open('a') as stream:
            stream.write(json.dumps(entry, allow_nan=False) + '\n')
        self.cursor = end

    @contextmanager
    def stage(self, name, owners):
        start = time.perf_counter()
        self.record('controller_overhead', self.previous, self.cursor, start)
        status = 'ok'
        try:
            yield
        except BaseException:
            status = 'failed'
            raise
        finally:
            self.record(name, owners, start, time.perf_counter(), status)
            self.previous = list(owners)

    def seal(self):
        self.record('controller_overhead', self.previous, self.cursor, time.perf_counter())

    def charged(self, strategy):
        return sum(x['core_seconds'] for x in self.entries if strategy in x['charged_to'])


def run(command, log, env):
    with Path(log).open('w') as stream:
        subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT,
                       env=env, check=True)


def launcher(mode, ranks, threads):
    if mode == 'direct':
        if ranks != 1:
            raise ValueError('direct launcher requires ranks=1')
        return []
    return ['srun', '--mpi=pmix_v5', '--exact', '--cpu-bind=cores',
            '-n', str(ranks), '-c', str(threads)]


def validate_run(config_path, ranks, threads):
    cfg = json.loads(Path(config_path).read_text())
    root = Path(cfg['output_dir'])
    meta = read_metadata(root / 'run_metadata.txt')
    for key, expected in [('ranks', ranks), ('threads_per_rank', threads),
                          ('master_seed', cfg['master_seed'])]:
        if int(meta[key]) != expected:
            raise ValueError(f'{root}: {key} differs from frozen configuration')
    with (root / 'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    tasks = {t['temperature_id']: t for t in cfg['temperatures']}
    if len(rows) != len(tasks) or {int(r['temperature_id']) for r in rows} != set(tasks):
        raise ValueError(f'{root}: missing/duplicate temperature summaries')
    for row in rows:
        tid = int(row['temperature_id'])
        task = tasks[tid]
        n = task.get('sweeps', cfg.get('pilot_sweeps', cfg.get('production_sweeps')))
        if int(row['rank']) != tid % ranks or int(row['sweeps']) != n:
            raise ValueError(f'{root}: ownership/sample count mismatch')
        if abs(float(row['T']) - task['T']) > ab.T_TOL:
            raise ValueError(f'{root}: temperature mismatch')
        with (root / f'T_id_{tid}.csv').open() as stream:
            count = 0
            for i, sample in enumerate(csv.DictReader(stream)):
                m, e = float(sample['abs_m']), float(sample['e'])
                if (int(sample['sweep']) != i or int(sample['chain_id']) != 0
                        or abs(float(sample['T']) - task['T']) > ab.T_TOL
                        or not math.isfinite(m) or not 0 <= m <= 1
                        or not math.isfinite(e) or not -2 <= e <= 2):
                    raise ValueError(f'{root}: invalid sample {i}')
                count += 1
        if count != n:
            raise ValueError(f'{root}: CSV has {count} samples, expected {n}')
    return rows


def predict_cost(n, costs, ids, ranks, threads, burnin, launch_seconds,
                 validation_seconds_per_sample=0.0):
    work = np.zeros(ranks)
    for tid, c, count in zip(ids, costs, n):
        work[tid % ranks] += c * (burnin + count) / threads
    return ranks * threads * (float(work.max()) + launch_seconds
                              + validation_seconds_per_sample * float(np.sum(n)))


def make_allocation(strategy, diag, costs, available, cfg, launch_seconds,
                    validation_seconds_per_sample=0.0):
    """Scale C's linear-surrogate budget until scheduled cost fits available."""
    args = (diag['v'], diag['g'], costs)
    n_min, n_max = cfg['n_min'], cfg['n_max']
    def predicted(n):
        return predict_cost(n, costs, diag['ids'], cfg['ranks'], cfg['threads'],
                            cfg['base']['burnin_sweeps'], launch_seconds,
                            validation_seconds_per_sample)
    minimum = np.full(len(costs), n_min)
    # C uses sum(c)*n for uniform and dot(c, full(n)) for adaptive
    # feasibility. Those reductions can differ by an ULP. Bracket above both
    # evaluations, without relaxing either solver's actual budget constraint.
    low = math.nextafter(max(float(np.sum(costs) * n_min),
                             float(np.dot(costs, np.full(len(costs), float(n_min))))), math.inf)
    high = max(low, math.nextafter(max(float(np.sum(costs) * n_max),
                                      float(np.dot(costs, np.full(len(costs), float(n_max))))), math.inf))
    if predicted(minimum) > available:
        raise ValueError(f'{strategy}: insufficient budget after measured overheads; '
                         'retain this run and choose a new predeclared budget')
    best = ab.allocate(strategy, *args, low, n_min, n_max)
    for _ in range(55):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        result = ab.allocate(strategy, *args, mid, n_min, n_max)
        if predicted(result['n']) <= available:
            best, low = result, mid
        else:
            high = mid
    return best, predicted(best['n'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--binary', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rep', type=int, default=1)
    ap.add_argument('--launcher', choices=('srun', 'direct'), default='srun')
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    ab.check_bounds(cfg['n_min'], cfg['n_max'])
    base = cfg['base']
    if args.rep < 1 or cfg['ranks'] < 1 or cfg['threads'] < 1:
        raise ValueError('rep/ranks/threads must be positive')
    if not math.isfinite(cfg['budget_total']) or cfg['budget_total'] <= 0:
        raise ValueError('budget_total must be finite and positive')
    if not 0 < cfg['cost_relative_tolerance'] < 1:
        raise ValueError('cost tolerance must be in (0,1)')
    common_reserve = cfg.get('common_overhead_reserve_core_seconds', 0.0)
    if not math.isfinite(common_reserve) or common_reserve < 0:
        raise ValueError('common overhead reserve must be finite and nonnegative')
    reserved = cfg['ranks'] * cfg['threads']
    if args.launcher == 'srun':
        if not os.environ.get('SLURM_JOB_ID'):
            raise ValueError('run the controller once inside a Slurm allocation')
        if int(os.environ.get('SLURM_CPUS_ON_NODE', '0')) != reserved:
            raise ValueError('development runner requires one node and exactly ranks*threads allocated CPUs')
        if int(os.environ.get('SLURM_JOB_NUM_NODES', '1')) != 1:
            raise ValueError('development runner currently supports one allocated node')
    binary = str(Path(args.binary).resolve())
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    ledger = Ledger(root, reserved)
    env = dict(os.environ, OMP_NUM_THREADS=str(cfg['threads']), OMP_DYNAMIC='FALSE',
               OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg')
    prefix = launcher(args.launcher, cfg['ranks'], cfg['threads'])
    manifest = dict(status='running', purpose=cfg['purpose'], config=cfg, rep=args.rep,
                    binary=binary, launcher=prefix, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                    cost_scope=('reserved CPUs x controller wall intervals; excludes job setup/teardown'
                                if args.launcher == 'srun' else
                                'local development proxy: configured CPUs x controller wall; no Slurm reservation'),
                    budget_cross_correlation='same seed_base/rep reuses production seeds across budgets')
    save(root / 'manifest.json', manifest)
    try:
        with ledger.stage('calibration', STRATEGIES):
            features = subprocess.check_output([binary, '--build-info'], text=True, env=env).strip()
            if args.launcher == 'srun' and ('mpi=1' not in features or 'openmp=1' not in features):
                raise ValueError('parallel build features missing')
            calibration = dict(base, master_seed=ab.derive_seed(cfg['seed_base'], 3, args.rep, 0),
                               pilot_sweeps=cfg['calibration_sweeps'],
                               output_dir=str(root / 'calibration'))
            save(root / 'calibration.json', calibration)
            before = time.perf_counter()
            run(prefix + [binary, '--config', root / 'calibration.json'], root / 'calibration.log', env)
            launch_wall = time.perf_counter() - before
            validation_start = time.perf_counter()
            rows = validate_run(root / 'calibration.json', cfg['ranks'], cfg['threads'])
            validation_rate = ((time.perf_counter() - validation_start) /
                               (len(rows) * cfg['calibration_sweeps']))
            rows.sort(key=lambda r: int(r['temperature_id']))
            ids = [int(r['temperature_id']) for r in rows]
            costs = np.array([cfg['threads'] * float(r['task_seconds']) /
                              (base['burnin_sweeps'] + cfg['calibration_sweeps']) for r in rows])
            ab.check_costs(costs)
            launch_seconds = max(0.0, launch_wall - max(float(r['max_rank_seconds']) for r in rows))
            save(root / 'calibration_model.json', dict(ids=ids, task_core_seconds_per_sweep=costs.tolist(),
                 launcher_seconds=launch_seconds, method='task-time linear surrogate plus static-rank makespan',
                 validation_seconds_per_sample=validation_rate,
                 common_overhead_reserve_core_seconds=common_reserve,
                 caveat='burn-in and sampling costs approximated together; actual ledger determines cost'))
        pilot_root = root / 'pilot'
        rep_dir = pilot_root / f'rep_{args.rep:03d}'
        with ledger.stage('pilot_setup', ADAPTIVE):
            pilot_path = make_pilot_config(base, args.rep, cfg['seed_base'], str(pilot_root))
        for attempt in range(1, 11):
            with ledger.stage(f'pilot_{attempt}', ADAPTIVE):
                run(prefix + [binary, '--config', pilot_path], root / f'pilot_{attempt}.log', env)
                validate_run(pilot_path, cfg['ranks'], cfg['threads'])
            with ledger.stage(f'diagnostics_{attempt}', ADAPTIVE):
                run([sys.executable, HERE / 'diagnostics.py', '--input', rep_dir,
                     '--config', cfg['diagnostics_config'], '--seed-base', cfg['seed_base']],
                    root / f'diagnostics_{attempt}.log', env)
                diag_path = rep_dir / 'pilot_diagnostics.csv'
                if diag_path.exists():
                    diag = ab.load_diagnostics(diag_path)
                    break
                pending = sorted(rep_dir.glob('run_*/extension.json'))
                if not pending:
                    raise ValueError('diagnostics produced neither a final table nor an extension')
                pilot_path = pending[-1].parent / 'pilot_config.json'
        else:
            raise ValueError('pilot extension limit exceeded')
        if diag['ids'] != ids:
            raise ValueError('calibration/pilot temperature IDs differ')
        order = list(STRATEGIES)
        random.Random(ab.derive_seed(cfg['seed_base'], 4, args.rep, 0)).shuffle(order)
        plans = {}
        plan_dir = root / 'plans'
        plan_dir.mkdir()
        for s in order:
            with ledger.stage('planning_' + s, [s]):
                available = cfg['budget_total'] - ledger.charged(s) - common_reserve
                result, predicted = make_allocation(s, diag, costs, available, cfg, launch_seconds,
                                                    validation_rate)
                plan = dict(L=base['L'], init=base['init'], q=base['q'],
                            burnin_sweeps=base['burnin_sweeps'],
                            master_seed=ab.derive_seed(cfg['seed_base'], ab.DOMAIN_PRODUCTION,
                                                       args.rep, STRATEGIES.index(s)),
                            output_dir=str(root / 'production' / s),
                            temperatures=[dict(temperature_id=tid, T=float(T), sweeps=int(n))
                                          for tid, T, n in zip(ids, diag['T'], result['n'])])
                save(plan_dir / f'{s}.json', plan)
                save(plan_dir / f'{s}_allocation.json', dict(predicted_production_core_seconds=predicted,
                     available_before_planning_core_seconds=available, solver=result['solver'],
                     fallback_reason=result['fallback_reason'], n=result['n'].tolist(),
                     common_overhead_reserve_core_seconds=common_reserve,
                     at_n_max=[int(n) == cfg['n_max'] for n in result['n']],
                     all_at_n_max=all(int(n) == cfg['n_max'] for n in result['n']),
                     planning_overhead_not_reserved_in_model=True))
                plans[s] = plan
        seeds = [p['master_seed'] for p in plans.values()]
        other_seeds = [calibration['master_seed']] + [json.loads(p.read_text())['master_seed']
                      for p in rep_dir.glob('run_*/pilot_config.json')]
        if len(set(seeds)) != len(seeds) or set(seeds) & set(other_seeds):
            raise ValueError('production/calibration/pilot seed collision')
        # Plans are frozen before any production observations are generated.
        hashes = {s: hashlib.sha256((plan_dir / f'{s}.json').read_bytes()).hexdigest() for s in order}
        save(root / 'frozen_plans.json', dict(order=order, sha256=hashes))
        for s in order:
            with ledger.stage('production_' + s, [s]):
                path = plan_dir / f'{s}.json'
                if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[s]:
                    raise ValueError('frozen plan changed')
                if Path(plans[s]['output_dir']).exists():
                    raise ValueError('production output already exists')
                run(prefix + [binary, '--plan', path], root / f'production_{s}.log', env)
                validate_run(path, cfg['ranks'], cfg['threads'])
        manifest.update(status='production_complete', order=order, build_info=features)
        manifest['all_strategies_identical_sweeps'] = len({tuple(t['sweeps'] for t in
            plans[s]['temperatures']) for s in STRATEGIES}) == 1
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        ledger.seal()
        actual = {s: ledger.charged(s) for s in STRATEGIES}
        tolerance = cfg['cost_relative_tolerance']
        manifest.update(actual_core_seconds=actual,
            physical_controller_core_seconds=sum(e['core_seconds'] for e in ledger.entries),
            cost_matched={s: abs(v / cfg['budget_total'] - 1) <= tolerance for s, v in actual.items()})
        save(root / 'manifest.json', manifest)
    print(f'D production complete: {root}')
    print('Actual policy costs:', actual, 'matched:', manifest['cost_matched'])
    if manifest['all_strategies_identical_sweeps']:
        print('Allocation diagnostic: all strategies received identical sweep vectors; '
              'this run cannot demonstrate different allocation behavior.')
    return 0


if __name__ == '__main__':
    main()
