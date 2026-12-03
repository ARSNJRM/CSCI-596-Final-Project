#!/usr/bin/env python3
"""Independent finite-L reference with fixed hot/cold and length checks."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from allocate_budget import derive_seed
from analyze_experiment import load_observables
from diagnostics import diagnose, load_config
from run_experiment import launcher, run, save, validate_run


def reference_plan(cfg, root):
    settings=cfg['reference']; jobs=[]
    if (len(settings['lengths'])!=2 or settings['lengths'][0]>=settings['lengths'][1]
            or len(settings['reps'])<2 or len(set(settings['reps']))!=len(settings['reps'])
            or set(settings['initializations'])!={'rand','up'}):
        raise ValueError('reference needs two increasing lengths and independent hot/cold repeats')
    grid = {str(t['temperature_id']) for t in cfg['base']['temperatures']}
    overrides = settings.get('temperature_lengths', {})
    if set(overrides) - grid:
        raise ValueError('reference length overrides contain unknown temperature IDs')
    for lengths in [settings['lengths']] + list(overrides.values()):
        if (len(lengths)!=2 or any(type(n) is not int or n<2 for n in lengths)
                or lengths[0]>=lengths[1]):
            raise ValueError('reference lengths must be two increasing positive integers')
    for level,n in enumerate(settings['lengths']):
        for rep in settings['reps']:
            for init_index,init in enumerate(settings['initializations']):
                name=f'n{n}_{init}_rep{rep}'
                plan=dict(cfg['base'],init=init,burnin_sweeps=settings['burnin_sweeps'],
                          pilot_sweeps=n,master_seed=derive_seed(cfg['seed_base'],5,rep,2*level+init_index),
                          output_dir=str(Path(root)/'chains'/name))
                counts = {str(t['temperature_id']):overrides.get(str(t['temperature_id']), settings['lengths'])[level]
                          for t in cfg['base']['temperatures']}
                plan['temperatures'] = [dict(t, sweeps=counts[str(t['temperature_id'])])
                                        for t in cfg['base']['temperatures']]
                jobs.append(dict(name=name,level=level,rep=rep,init=init,n=n,n_by_id=counts,config=plan))
    if len({j['config']['master_seed'] for j in jobs})!=len(jobs):
        raise ValueError('reference seed collision')
    return jobs


def sample(config, binary, root, mode='srun'):
    cfg=json.loads(Path(config).read_text());root=Path(root).resolve()
    prefix=launcher(mode,cfg['ranks'],cfg['threads'])
    cores=cfg['ranks']*cfg['threads']
    if mode=='srun' and (int(os.environ.get('SLURM_CPUS_ON_NODE','0'))!=cores
                         or int(os.environ.get('SLURM_JOB_NUM_NODES','1'))!=1):
        raise ValueError('reference allocation must match the configured single-node layout')
    root.mkdir(parents=True,exist_ok=False);(root/'configs').mkdir()
    jobs=reference_plan(cfg,root)
    env=dict(os.environ,OMP_NUM_THREADS=str(cfg['threads']),OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1')
    manifest=dict(config=cfg,jobs=jobs,status='running',sample_job_id=os.environ.get('SLURM_JOB_ID'),
                  binary=str(Path(binary).resolve()),kind='independent reference, outside policy budgets')
    save(root/'manifest.json',manifest)
    timings=[]
    try:
        features=__import__('subprocess').check_output([manifest['binary'],'--build-info'],text=True,env=env)
        if mode=='srun' and ('openmp=1' not in features or 'mpi=1' not in features):
            raise ValueError('reference requires the parallel build')
        for job in jobs:
            path=root/'configs'/f"{job['name']}.json";save(path,job['config'])
            job['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            before=time.perf_counter()
            run(prefix+[manifest['binary'],'--config',path],root/f"{job['name']}.log",env)
            simulation=time.perf_counter()-before
            before=time.perf_counter();validate_run(path,cfg['ranks'],cfg['threads'])
            timings.append(dict(run=job['name'],simulation_wall_seconds=simulation,
                                validation_wall_seconds=time.perf_counter()-before,reserved_cpus=cores))
            save(root/'timings.json',timings)
            print('Reference sampled:',job['name'],flush=True)
        manifest['status']='sample_complete'
    except BaseException as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save(root/'manifest.json',manifest)


def pooled(xs, tolerance):
    if len(xs)<2 or len({len(x) for x in xs})!=1:
        raise ValueError('pooling requires equal-length independent chains')
    diag_cfg=load_config('configs/diagnostics.json')
    diagnostics=[diagnose(x,diag_cfg) for x in xs]
    gs=[max(1.0,d['g_ips']) if math.isfinite(d['g_ips']) else None for d in diagnostics]
    means=np.array([float(np.mean(x)) for x in xs]);curve=[]
    length=math.ceil(5*max(gs)) if all(g is not None for g in gs) else len(xs[0])
    while len(xs[0])//length>=20:
        n=len(xs[0])//length
        blocks=np.concatenate([x[:n*length].reshape(n,length).mean(axis=1) for x in xs])
        curve.append(dict(block_length=length,blocks_per_chain=n,
                          se=float(blocks.std(ddof=1)/math.sqrt(len(blocks)))))
        length*=2
    tail=[p['se'] for p in curve[-3:]]
    stable=len(tail)==3 and max(tail)>0 and (max(tail)-min(tail))/max(tail)<=tolerance
    between=float(means.std(ddof=1)/math.sqrt(len(means)))
    se=max(between,curve[-1]['se']) if curve else None
    return dict(mean=float(means.mean()),se=se,stable=stable,
                diagnostics_ok=all(d['v_status']=='ok' and d['g_status']=='ok' for d in diagnostics),
                chain_means=means.tolist(),g=gs,between_chain_se=between,blocks=curve)


def contrast(left,right,z_limit):
    if left['se'] is None or right['se'] is None:
        return dict(z=None,status='inconclusive')
    se=math.hypot(left['se'],right['se'])
    if not se>0:
        return dict(z=None,status='inconclusive')
    z=abs(left['mean']-right['mean'])/se
    return dict(z=z,status='consistent_at_measured_precision' if z<=z_limit else 'inconsistent')


def report(directory):
    root=Path(directory).resolve();manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='sample_complete':
        raise ValueError('reference sampling is incomplete')
    cfg=manifest['config'];settings=cfg['reference'];jobs=manifest['jobs']
    out=root/'analysis';out.mkdir(exist_ok=False)
    ref=dict(L=cfg['base']['L'],independent=True,
             master_seeds=[j['config']['master_seed'] for j in jobs],temperatures=[],
             method='equal-weight longest independent chains; max(pooled blocked SE, between-chain SE)',
             checks={},validated=True)
    with (root/'report_job.json').open('x') as stream:
        json.dump(dict(job_id=os.environ.get('SLURM_JOB_ID'),sample_job_id=manifest['sample_job_id']),stream)
    for task in cfg['base']['temperatures']:
        tid,T=task['temperature_id'],task['T'];data={}
        for job in jobs:
            path=root/'configs'/f"{job['name']}.json"
            if hashlib.sha256(path.read_bytes()).hexdigest()!=job['sha256']:
                raise ValueError('reference configuration changed after sampling')
            series=load_observables(root/'chains'/job['name']/f'T_id_{tid}.csv',T)
            if len(series['abs_m'])!=job.get('n_by_id', {}).get(str(tid), job['n']):
                raise ValueError('reference chain sample count mismatch')
            data[job['name']]=series
        checks={}
        for observable in ('abs_m','e'):
            groups={}
            for level in (0,1):
                selected=[data[j['name']][observable] for j in jobs if j['level']==level]
                groups[f'length_{level}']=pooled(selected,settings['blocking_relative_tolerance'])
            for init in settings['initializations']:
                selected=[data[j['name']][observable] for j in jobs if j['level']==1 and j['init']==init]
                groups[init]=pooled(selected,settings['blocking_relative_tolerance'])
            length_check=contrast(groups['length_0'],groups['length_1'],settings['z_limit'])
            init_check=contrast(groups['rand'],groups['up'],settings['z_limit'])
            accepted=(groups['length_1']['stable'] and groups['length_1']['diagnostics_ok']
                      and length_check['status']=='consistent_at_measured_precision'
                      and init_check['status']=='consistent_at_measured_precision')
            checks[observable]=dict(groups=groups,length_check=length_check,init_check=init_check,accepted=accepted)
            ref['validated']=ref['validated'] and accepted
        final=checks['abs_m']['groups']['length_1']
        lengths = settings.get('temperature_lengths', {}).get(str(tid), settings['lengths'])
        ref['temperatures'].append(dict(temperature_id=tid,T=T,abs_m=final['mean'],se=final['se'],
                                        lengths=lengths,chains_per_length=2*len(settings['reps'])))
        ref['checks'][str(tid)]=checks
        save(out/'reference_candidate.json',ref)
        print(f'Reference T={T}: accepted={all(c["accepted"] for c in checks.values())}',flush=True)
    save(out/'reference_candidate.json',ref)
    if ref['validated']:
        save(root/'reference.json',ref)
        print('REFERENCE CHECKS PASSED')
        return 0
    print('REFERENCE INCONCLUSIVE: all data retained; repeated-study dependencies will not start')
    return 2


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('sample','report'))
    ap.add_argument('--config');ap.add_argument('--binary');ap.add_argument('--out')
    ap.add_argument('--input');ap.add_argument('--launcher',choices=('srun','direct'),default='srun')
    args=ap.parse_args()
    if args.action=='sample':
        if not all((args.config,args.binary,args.out)):ap.error('sample requires --config --binary --out')
        sample(args.config,args.binary,args.out,args.launcher);return 0
    if not args.input:ap.error('report requires --input')
    return report(args.input)


if __name__=='__main__':
    sys.exit(main())
