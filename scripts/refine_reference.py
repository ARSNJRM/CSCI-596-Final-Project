#!/usr/bin/env python3
"""Refine D's reference with fixed new chains; reuse all frozen production runs."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from step8_9_study import accounting, archive_results, job_states, queued_jobs, snapshot_hashes


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def production_hashes(study, manifest):
    paths = [study/'study.json', Path(manifest['reference_root'])/'reference.json']
    for cell in manifest['runs']:
        root = Path(cell['input'])
        paths += [root/name for name in ('manifest.json', 'job_cost.json', 'frozen_plans.json',
                                        'analysis/magnetization.csv', 'calibration.json')]
        paths += list((root/'plans').glob('*.json'))
    return {str(p):digest(p) for p in paths}


def prepare(study, directory, config):
    study = Path(study).resolve()
    previous = json.loads((study/'study.json').read_text())
    if previous.get('status') != 'results_generated' or len(previous['runs']) != 10:
        raise ValueError('need the completed two-budget, five-repeat D study')
    original_source = Path(previous['source'])
    if snapshot_hashes(original_source) != previous['source_sha256']:
        raise ValueError('original frozen source changed')
    settings = json.loads(Path(config).read_text())
    cfg = dict(previous['config'], reference=settings['reference'])
    if 'temperature_ids' in settings:
        selected = settings['temperature_ids']
        grid = {t['temperature_id'] for t in cfg['base']['temperatures']}
        if not selected or len(set(selected)) != len(selected) or set(selected)-grid:
            raise ValueError('invalid fixed reference repair temperature IDs')
        cfg['base'] = dict(cfg['base'], temperatures=[t for t in cfg['base']['temperatures']
                                                    if t['temperature_id'] in selected])
    from run_reference import reference_plan
    jobs = reference_plan(cfg, Path(directory)/'planned')
    old_reference = json.loads((Path(previous['reference_root'])/'reference.json').read_text())
    new_seeds = {j['config']['master_seed'] for j in jobs}
    used = set(old_reference['master_seeds'])
    for cell in previous['runs']:
        root = Path(cell['input'])
        paths = list((root/'plans').glob('*.json'))
        paths = [p for p in paths if not p.name.endswith('_allocation.json')]
        paths += list(root.glob('pilot/rep_*/run_*/pilot_config.json')) + [root/'calibration.json']
        used.update(json.loads(p.read_text())['master_seed'] for p in paths)
    if new_seeds & used:
        raise ValueError('new reference seeds overlap previous reference/pilot/production/calibration')
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    origin = Path(__file__).resolve().parent.parent
    source = root/'source'
    source.mkdir()
    # Keep the original simulator; update only reference/reporting orchestration.
    for folder in ('include','src'):
        shutil.copytree(original_source/folder, source/folder)
    shutil.copy2(original_source/'CMakeLists.txt', source/'CMakeLists.txt')
    for folder in ('scripts','configs'):
        shutil.copytree(origin/folder, source/folder, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(origin/'requirements.txt', source/'requirements.txt')
    save(source/'configs/study-frozen.json', cfg)
    hashes = snapshot_hashes(source)
    hashes['requirements.txt'] = digest(source/'requirements.txt')
    manifest = dict(study=str(study), origin=str(origin), config=cfg, source=str(source),
                    source_sha256=hashes, input_sha256=production_hashes(study, previous), jobs=[],
                    status='prepared', fixed_design=True,
                    purpose='reference-only follow-up; original production, budgets and primary results retained')
    save(root/'refinement.json', manifest)
    return root, manifest


def failed_temperature_ids(reference):
    return {int(tid) for tid,checks in reference['checks'].items()
            if any(c['accepted'] is not True for c in checks.values())}


def prepare_repair(parent, directory, config):
    parent = Path(parent).resolve()
    previous = json.loads((parent/'refinement.json').read_text())
    if previous.get('parent_refinement'):
        raise ValueError('the fixed repair batch has already been attempted; retain an inconclusive outcome')
    verify(previous)
    candidate = Path(previous['reference_root'])/'analysis/reference_candidate.json'
    ref = json.loads(candidate.read_text())
    settings = json.loads(Path(config).read_text())
    for key in ('z_limit','blocking_relative_tolerance','initializations'):
        if settings['reference'][key] != previous['config']['reference'][key]:
            raise ValueError('repair must retain the original acceptance thresholds and start types')
    if settings['reference']['burnin_sweeps'] < previous['config']['reference']['burnin_sweeps']:
        raise ValueError('repair cannot reduce reference burn-in')
    if ref.get('validated') is not False or failed_temperature_ids(ref) != set(settings['temperature_ids']):
        raise ValueError('repair must target exactly the failed temperatures in the retained candidate')
    from run_reference import reference_plan
    cfg = dict(previous['config'], reference=settings['reference'])
    cfg['base'] = dict(cfg['base'],temperatures=[t for t in cfg['base']['temperatures']
                                                if t['temperature_id'] in settings['temperature_ids']])
    seeds = {j['config']['master_seed'] for j in reference_plan(cfg, Path(directory)/'planned')}
    if seeds & set(ref['master_seeds']):
        raise ValueError('repair seeds overlap the failed reference attempt')
    root,manifest = prepare(previous['study'],directory,config)
    manifest.update(parent_refinement=str(parent),parent_reference_root=previous['reference_root'],
        repair_temperature_ids=settings['temperature_ids'],
        repair_rule='one fixed independent batch at failed temperatures; unchanged acceptance thresholds; retain failed attempt',
        purpose='targeted reference repair after an uncertainty diagnostic failure, not selected by MSE ranking')
    manifest['input_sha256'].update({str(parent/'refinement.json'):digest(parent/'refinement.json'),
                                   str(candidate):digest(candidate)})
    save(root/'refinement.json',manifest)
    return root,manifest


def composite_reference(parent_candidate, patch, temperature_ids):
    """Replace only the predeclared failed endpoints; never promote a failed flag."""
    parent = json.loads(Path(parent_candidate).read_text())
    replacement = json.loads(Path(patch).read_text())
    selected = set(temperature_ids)
    if parent.get('validated') is not False or failed_temperature_ids(parent) != selected:
        raise ValueError('parent failure set differs from the fixed repair plan')
    if replacement.get('validated') is not True or failed_temperature_ids(replacement):
        raise ValueError('replacement reference must pass all original checks')
    old = {t['temperature_id']:t for t in parent['temperatures']}
    new = {t['temperature_id']:t for t in replacement['temperatures']}
    if (replacement['L'] != parent['L'] or set(new) != selected
            or any(new[i]['T'] != old[i]['T'] for i in selected)
            or set(parent['master_seeds']) & set(replacement['master_seeds'])):
        raise ValueError('replacement grid, lattice or seed independence mismatch')
    result = copy.deepcopy(parent)
    result['temperatures'] = [new[t['temperature_id']] if t['temperature_id'] in selected else t
                              for t in result['temperatures']]
    for tid in selected:
        result['checks'][str(tid)] = replacement['checks'][str(tid)]
    result['master_seeds'] += replacement['master_seeds']
    result['validated'] = not failed_temperature_ids(result)
    result['independent'] = parent.get('independent') is True and replacement.get('independent') is True
    result['method'] = 'fixed targeted reference repair; retained endpoints elsewhere; equal-weight longest chains within each endpoint'
    result['repair_provenance'] = dict(parent_candidate_sha256=digest(parent_candidate),
        replacement_sha256=digest(patch),replaced_temperature_ids=sorted(selected),
        original_candidate_validated=False,acceptance_thresholds_changed=False,
        limitation='follow-up planned after diagnostic failure; not the original reference design')
    return result


def verify(manifest):
    source = Path(manifest['source'])
    hashes = snapshot_hashes(source)
    hashes['requirements.txt'] = digest(source/'requirements.txt')
    if hashes != manifest['source_sha256']:
        raise ValueError('frozen refinement source changed')
    if any(digest(p) != h for p,h in manifest['input_sha256'].items()):
        raise ValueError('original production/provenance changed after refinement was frozen')


def schedule(root, manifest, account, submitter=None, queue_count=queued_jobs, sleeper=time.sleep,
             state_reader=job_states):
    verify(manifest)
    source = Path(manifest['source'])
    env = dict(os.environ, ISING_VENV=str(Path(manifest['origin'])/'.venv-carc'))
    by_role = {j['role']:j['id'] for j in manifest['jobs']}
    with (root/'.submission.lock').open('x'):
        pass
    def queue(role, script, args, predecessor=None, cpus=1, memory='4G', limit='01:00:00'):
        if role in by_role:
            return by_role[role]
        while queue_count() >= 4:
            print('Waiting for a queue slot; use status to see all three stages', flush=True)
            sleeper(15)
        command = ['sbatch','--parsable',f'--account={account}',f'--chdir={source}',
                   f'--mem={memory}',f'--time={limit}']
        if cpus == 1:
            command += ['--ntasks=1','--cpus-per-task=1']
        elif manifest['config'].get('node'):
            command += [f"--nodelist={manifest['config']['node']}"]
        if predecessor:
            state = state_reader([predecessor]).get(predecessor)
            if state and (state[0] not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','COMPLETED')
                          or state[0]=='COMPLETED' and state[1]!='0:0'):
                raise ValueError(f'predecessor {predecessor} failed: {state}')
            if state != ('COMPLETED','0:0'):
                command += [f'--dependency=afterok:{predecessor}','--kill-on-invalid-dep=yes']
        command += [str(source/'scripts'/script)] + list(map(str,args))
        job = (submitter(command) if submitter else subprocess.check_output(
            command, text=True, cwd=source, env=env)).strip().split(';')[0]
        if not job.isdecimal():
            raise ValueError('invalid sbatch job ID')
        manifest['jobs'].append(dict(role=role,id=job,command=command))
        by_role[role] = job
        save(root/'refinement.json', manifest)
        print(f'{role}: {job}', flush=True)
        return job
    try:
        sample = queue('sample','carc_reference.sbatch',['sample',source/'configs/study-frozen.json'],cpus=4)
        reference_root = source/'results/step8_9'/f'reference_job_{sample}'
        manifest['reference_root'] = str(reference_root)
        report = queue('report','carc_reference.sbatch',['report',reference_root],sample,memory='16G')
        manifest['finish_job'] = queue('finish','carc_refine_finish.sbatch',[root],report,memory='4G',limit='00:15:00')
        manifest['status'] = 'submitted'
        manifest.pop('error',None)
        save(root/'refinement.json',manifest)
    except BaseException as exc:
        manifest.update(status='submission_failed',error=f'{type(exc).__name__}: {exc}')
        save(root/'refinement.json',manifest)
        raise
    finally:
        (root/'.submission.lock').unlink()
    print(f'Refinement: {root}\nFinal job: {manifest["finish_job"]}')


def bundle(root, manifest):
    study = Path(manifest['study'])
    previous = json.loads((study/'study.json').read_text())
    original = archive_results(study, previous, root/'original_study.tar.gz')
    output = root/'d_refined_results.tar.gz'
    with tarfile.open(output,'w:gz') as tar:
        for name in ('comparison','refinement.json','accounting','raw_data_locations.json'):
            tar.add(root/name,arcname=name)
        tar.add(original,arcname=original.name)
        for name in manifest['source_sha256']:
            tar.add(Path(manifest['source'])/name,arcname=f'refinement_source/{name}')
        reference = Path(manifest['reference_root'])
        for name in ('reference.json','manifest.json','timings.json','report_job.json','configs','source','analysis'):
            tar.add(reference/name,arcname=f'refined_reference/{name}')
        for job in manifest['jobs']:
            for prefix in ('ising-reference','ising-d-refined'):
                log = Path(manifest['source'])/f'{prefix}-{job["id"]}.out'
                if log.exists(): tar.add(log,arcname=f'logs/{log.name}')
        if manifest.get('parent_refinement'):
            parent = Path(manifest['parent_refinement'])
            tar.add(parent/'refinement.json',arcname='prior_attempt/refinement.json')
            prior = json.loads((parent/'refinement.json').read_text())
            for name in prior['source_sha256']:
                tar.add(Path(prior['source'])/name,arcname=f'prior_attempt/frozen_source/{name}')
            for name in ('manifest.json','timings.json','report_job.json','configs','source','analysis'):
                tar.add(Path(prior['reference_root'])/name,arcname=f'prior_attempt/reference/{name}')
            for job in prior['jobs']:
                for prefix in ('ising-reference','ising-d-refined'):
                    log = Path(prior['source'])/f'{prefix}-{job["id"]}.out'
                    if log.exists(): tar.add(log,arcname=f'prior_attempt/logs/{log.name}')
            tar.add(root/'composite_reference.json',arcname='composite_reference.json')
    print('Download:', output)


def finish(directory):
    from compare_strategies import compare
    root = Path(directory).resolve()
    manifest = json.loads((root/'refinement.json').read_text())
    verify(manifest)
    study = Path(manifest['study'])
    previous = json.loads((study/'study.json').read_text())
    inputs = [cell['input'] for cell in previous['runs']]
    reference = Path(manifest['reference_root'])/'reference.json'
    if manifest.get('parent_refinement'):
        candidate = Path(manifest['parent_reference_root'])/'analysis/reference_candidate.json'
        reference = root/'composite_reference.json'
        save(reference,composite_reference(candidate,Path(manifest['reference_root'])/'reference.json',
                                            manifest['repair_temperature_ids']))
    compare(inputs,reference,root/'comparison',
            sensitivity_references=[('original',Path(previous['reference_root'])/'reference.json')])
    records = root/'accounting'
    records.mkdir()
    costs = {}
    for job in manifest['jobs']:
        if job['role']=='finish': continue
        raw,cost = accounting(job['id'])
        (records/f"{job['role']}_sacct.txt").write_text(raw)
        costs[job['role']] = cost
    prior_costs = {}
    if manifest.get('parent_refinement'):
        parent = json.loads((Path(manifest['parent_refinement'])/'refinement.json').read_text())
        for job in parent['jobs']:
            raw,cost = terminal_accounting(job['id'])
            (records/f"prior_{job['role']}_sacct.txt").write_text(raw)
            prior_costs[job['role']] = cost
    save(root/'comparison/refinement_costs.json',dict(
        reference_followup_core_seconds=sum(costs.values())+sum(prior_costs.values()),
        new_reference_core_seconds=sum(costs.values()),prior_attempt_core_seconds=sum(prior_costs.values()),
        stages=costs,prior_attempt_stages=prior_costs,
        finish_job_cost_pending_completion=True,production_rerun_core_seconds=0))
    save(root/'raw_data_locations.json',dict(raw_chains_in_bundle=False,
        original_reference=str(Path(previous['reference_root'])/'chains'),
        new_reference=str(Path(manifest['reference_root'])/'chains'),
        prior_reference=str(Path(manifest['parent_reference_root'])/'chains')
            if manifest.get('parent_reference_root') else None,
        production=[str(Path(p)/'production') for p in inputs],
        note='Keep these CARC directories for chain-level audits; bundles contain cached means and provenance'))
    manifest['status']='results_generated'
    save(root/'refinement.json',manifest)
    bundle(root,manifest)
    flags=json.loads((root/'comparison/comparison.json').read_text())
    print('D REFERENCE FOLLOW-UP COMPLETE; reference_precision_sufficient=',flags['reference_precision_sufficient'])
    print('A precision flag is not a strategy superiority test; all outcomes are retained.')


def terminal_accounting(job):
    """Failed diagnostic/reporting attempts consume resources too."""
    raw = subprocess.check_output(['sacct','-j',str(job),'-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS'],text=True)
    rows = [r for r in csv.DictReader(raw.splitlines(),delimiter='|') if r['JobIDRaw']==str(job)]
    terminal = ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL')
    if len(rows)!=1 or rows[0]['State'].split()[0].rstrip('+') not in terminal:
        raise ValueError(f'terminal accounting unavailable for prior attempt {job}')
    row = rows[0]
    cost = int(row['ElapsedRaw'])*int(row['AllocCPUS'])
    if cost < 0: raise ValueError('negative accounting cost')
    return raw,cost


def account(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root/'refinement.json').read_text())
    raw,cost = accounting(manifest['finish_job'])
    (root/'accounting/finish_sacct.txt').write_text(raw)
    path = root/'comparison/refinement_costs.json'
    totals = json.loads(path.read_text())
    totals.update(finish_core_seconds=cost,finish_job_cost_pending_completion=False,
                  total_followup_core_seconds=totals['reference_followup_core_seconds']+cost)
    save(path,totals)
    bundle(root,manifest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('submit','repair','resume','finish','status','account'))
    ap.add_argument('--study',help='completed original study directory')
    ap.add_argument('--out',help='new refinement directory, or existing directory for resume/status/account')
    ap.add_argument('--config')
    ap.add_argument('--parent',help='failed reference refinement to retain and repair once')
    ap.add_argument('--account')
    args = ap.parse_args()
    if not args.out: ap.error('--out is required')
    if args.action in ('submit','repair','resume') and not args.account: ap.error('--account is required')
    if args.action in ('submit','repair'):
        # NumPy is loaded only for the seed/plan preflight, with BLAS threads capped.
        os.environ['OPENBLAS_NUM_THREADS']='1'
        if args.action=='repair':
            if not args.parent: ap.error('repair requires --parent')
            root,manifest = prepare_repair(args.parent,args.out,args.config or 'configs/reference_repair.json')
        else:
            if not args.study: ap.error('submit requires --study')
            root,manifest = prepare(args.study,args.out,args.config or 'configs/reference_refinement.json')
        schedule(root,manifest,args.account)
    elif args.action=='resume':
        root=Path(args.out).resolve()
        schedule(root,json.loads((root/'refinement.json').read_text()),args.account)
    elif args.action=='status':
        manifest=json.loads((Path(args.out)/'refinement.json').read_text())
        states=job_states([j['id'] for j in manifest['jobs']])
        for job in manifest['jobs']: print(job['role'],job['id'],*states.get(job['id'],('ACCOUNTING_PENDING','')))
        print('Submitted:',len(manifest['jobs']),'/ 3; production jobs to rerun: 0')
    else:
        {'finish':finish,'account':account}[args.action](args.out)


if __name__=='__main__':
    main()
