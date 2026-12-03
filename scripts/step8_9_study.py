#!/usr/bin/env python3
"""Freeze and submit the Step 8-9 reference + repeated study; aggregate results."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tarfile
import time

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def snapshot_hashes(root):
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('scripts','configs','include','src') for p in sorted((root/folder).rglob('*'))
            if p.is_file() and p.suffix not in ('.pyc',) and '__pycache__' not in p.parts}
    hashes['CMakeLists.txt']=hashlib.sha256((root/'CMakeLists.txt').read_bytes()).hexdigest()
    return hashes


def prepare(config, directory):
    cfg=json.loads(Path(config).read_text())
    if (not cfg.get('study_id') or len(cfg['budgets'])!=2 or len(set(cfg['budgets']))!=2
            or len(cfg['reps'])!=5 or len(set(cfg['reps']))!=5
            or any(r<1 for r in cfg['reps']) or (cfg['ranks'],cfg['threads'])!=(2,2)):
        raise ValueError('study requires an ID, two budgets, five repeat IDs and the 2x2 layout')
    root=Path(directory).resolve();root.mkdir(parents=True,exist_ok=False)
    origin=Path(__file__).resolve().parent.parent
    source=root/'source';source.mkdir()
    for folder in ('scripts','configs','include','src'):
        shutil.copytree(origin/folder,source/folder,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(origin/'CMakeLists.txt',source/'CMakeLists.txt')
    save(source/'configs/study-frozen.json',cfg)
    (root/'configs').mkdir()
    cells=[]
    for budget in cfg['budgets']:
        for rep in cfg['reps']:
            cell={k:v for k,v in cfg.items() if k not in ('reference','budgets','reps','node')}
            cell.update(budget_total=budget,
                        common_overhead_reserve_core_seconds=cfg['budget_reserve_map'][f'{budget:g}'])
            path=root/'configs'/f'B{budget:g}_rep{rep}.json';save(path,cell)
            cells.append(dict(budget=budget,rep=rep,config=str(path)))
    random.Random(cfg['seed_base']).shuffle(cells)
    manifest=dict(config=cfg,source=str(source),origin=str(origin),cells=cells,
                  source_sha256=snapshot_hashes(source),jobs=[],runs=[],status='prepared')
    save(root/'study.json',manifest)
    return root,manifest


def queued_jobs():
    import getpass
    raw=subprocess.check_output(['squeue','-h','-u',getpass.getuser(),'-o','%i'],text=True)
    return len([line for line in raw.splitlines() if line.strip()])


def job_states(ids):
    if not ids:return {}
    raw=subprocess.check_output(['sacct','-j',','.join(ids),'-n','-P',
        '--format=JobIDRaw,State,ExitCode'],text=True)
    result={}
    for line in raw.splitlines():
        parts=line.split('|')
        if len(parts)>=3 and parts[0] in ids:
            result[parts[0]]=(parts[1].split()[0].rstrip('+'),parts[2])
    return result


def schedule(root,manifest,account,submitter=None,queue_count=None,state_reader=None,
             sleeper=time.sleep,max_queued=4,poll_seconds=15):
    if max_queued<1 or poll_seconds<1:raise ValueError('queue limit and polling interval must be positive')
    cfg=manifest['config'];source=Path(manifest['source'])
    if snapshot_hashes(source)!=manifest['source_sha256']:
        raise ValueError('frozen source changed; do not replace the running study snapshot')
    for cell in manifest['cells']:
        expected={k:v for k,v in cfg.items() if k not in ('reference','budgets','reps','node')}
        expected.update(budget_total=cell['budget'],
            common_overhead_reserve_core_seconds=cfg['budget_reserve_map'][f"{cell['budget']:g}"])
        if json.loads(Path(cell['config']).read_text())!=expected:
            raise ValueError('frozen per-run configuration changed')
    queue_count=queue_count or ((lambda:0) if submitter else queued_jobs)
    state_reader=state_reader or ((lambda ids:{}) if submitter else job_states)
    env=dict(os.environ,ISING_VENV=str(Path(manifest['origin'])/'.venv-carc'))
    by_role={j['role']:j for j in manifest['jobs']}
    if len(by_role)!=len(manifest['jobs']):raise ValueError('duplicate roles in submission record')
    lock=root/'.submission.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    manifest.update(status='submitting',account=account)
    save(root/'study.json',manifest)
    def queue(script,args,role,dependency=None,report=False):
        if role in by_role:
            return by_role[role]['id']
        failures=0
        while True:
            states=state_reader([j['id'] for j in manifest['jobs']])
            for job,(state,exit_code) in states.items():
                if (state in ('FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','PREEMPTED')
                        or state.startswith('CANCELLED') or (state=='COMPLETED' and exit_code!='0:0')):
                    raise ValueError(f'predecessor job {job} ended {state} ({exit_code}); all results retained')
            count=queue_count()
            if count>=max_queued:
                print(f'Queue has {count} active/submitted jobs; waiting {poll_seconds}s for a slot',flush=True)
                sleeper(poll_seconds);continue
            command=['sbatch','--parsable',f'--account={account}',f'--chdir={source}']
            # Completed jobs may have expired from slurmctld; sacct still proves success.
            completed=dependency and states.get(dependency)==('COMPLETED','0:0')
            if dependency and not completed:
                command += [f'--dependency=afterok:{dependency}','--kill-on-invalid-dep=yes']
            if report:
                command += ['--ntasks=1','--cpus-per-task=1']
            elif cfg.get('node'):
                command += [f"--nodelist={cfg['node']}"]
            command += [str(source/'scripts'/script)]+list(map(str,args))
            try:
                value=(submitter(command) if submitter else subprocess.check_output(
                    command,text=True,cwd=source,env=env,stderr=subprocess.PIPE)).strip().split(';')[0]
            except subprocess.CalledProcessError as exc:
                message=(exc.stderr or exc.output or str(exc))
                if isinstance(message,bytes):message=message.decode(errors='replace')
                manifest['last_sbatch_error']=message;save(root/'study.json',manifest)
                failures+=1
                if failures<3 and any(term in message.lower() for term in
                    ('maxsubmit','maximum number of jobs','job submit limit')):
                    print(f'Slurm submission limit: {message.strip()}; waiting',flush=True)
                    sleeper(poll_seconds);continue
                raise
            if not value.isdecimal():raise ValueError('unexpected sbatch job ID: '+value)
            entry=dict(id=value,role=role,dependency=dependency,command=command)
            manifest['jobs'].append(entry);by_role[role]=entry
            save(root/'study.json',manifest)
            print(f'{role}: {value}',flush=True)
            return value
    try:
        ref_sample=queue('carc_reference.sbatch',['sample',source/'configs/study-frozen.json'],'reference_sample')
        ref_root=source/'results/step8_9'/f'reference_job_{ref_sample}'
        ref_report=queue('carc_reference.sbatch',['report',ref_root],'reference_report',ref_sample,True)
        manifest.update(reference_root=str(ref_root),reference_sample_job=ref_sample,reference_report_job=ref_report)
        previous=ref_report;recovered=[]
        for cell in manifest['cells']:
            sample=queue('carc_d_sample.sbatch',[cell['config'],cell['rep']],
                         f"sample_B{cell['budget']}_rep{cell['rep']}",previous)
            run_root=source/'results/d_split'/f'job_{sample}'
            report=queue('carc_d_report.sbatch',[run_root],
                         f"report_B{cell['budget']}_rep{cell['rep']}",sample,True)
            recovered.append(dict(cell,input=str(run_root),sample_job=sample,report_job=report))
            manifest['runs']=recovered
            save(root/'study.json',manifest);previous=report
        manifest['finish_job']=queue('carc_study_finish.sbatch',[root],'finish',previous,True)
        manifest['status']='submitted';manifest.pop('error',None);save(root/'study.json',manifest)
    except BaseException as exc:
        manifest.update(status='submission_failed',error=f'{type(exc).__name__}: {exc}')
        save(root/'study.json',manifest);raise
    finally:
        lock.unlink()
    print(f'Study: {root}\nFinal job: {manifest["finish_job"]}')
    return root


def submit(config,directory,account,submitter=None,**options):
    root,manifest=prepare(config,directory)
    return schedule(root,manifest,account,submitter,**options)


def resume(directory,account,submitter=None,**options):
    root=Path(directory).resolve();manifest=json.loads((root/'study.json').read_text())
    if manifest.get('finish_job'):
        print(f'All jobs already submitted. Final job: {manifest["finish_job"]}')
        return root
    return schedule(root,manifest,account,submitter,**options)


def accounting(job):
    for attempt in range(6):
        raw=subprocess.check_output(['sacct','-j',str(job),'-P',
            '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS'],text=True)
        rows=[r for r in csv.DictReader(raw.splitlines(),delimiter='|') if r['JobIDRaw']==str(job)]
        if len(rows)==1 and rows[0]['State']=='COMPLETED' and rows[0]['ExitCode']=='0:0':
            return raw,int(rows[0]['AllocCPUS'])*int(rows[0]['ElapsedRaw'])
        if attempt<5:time.sleep(2)
    raise ValueError(f'completed successful accounting unavailable for job {job}')


def finish(directory):
    # Only the allocated reporting job needs numerical libraries. Submission
    # and status on login nodes must remain standard-library-only.
    from compare_strategies import compare
    from reconcile_job_cost import main as reconcile, reconcile as reconcile_records
    root=Path(directory).resolve();manifest=json.loads((root/'study.json').read_text())
    if snapshot_hashes(Path(manifest['source']))!=manifest['source_sha256']:
        raise ValueError('frozen study source changed')
    reference=Path(manifest['reference_root'])/'reference.json'
    ref=json.loads(reference.read_text())
    if not ref.get('validated'):raise ValueError('reference checks did not pass')
    totals={}
    for key in ('reference_sample_job','reference_report_job'):
        raw,cost=accounting(manifest[key]);(root/f'{key}_sacct.txt').write_text(raw);totals[key]=cost
    inputs=[];physical=0
    for cell in manifest['runs']:
        directory=Path(cell['input']);raw,sample_cost=accounting(cell['sample_job'])
        report_raw,report_cost=accounting(cell['report_job'])
        (directory/'sample_accounting.txt').write_text(raw)
        (directory/'report_accounting.txt').write_text(report_raw)
        if not (directory/'job_cost.json').exists():
            reconcile(['--input',str(directory),'--sacct-file',str(directory/'sample_accounting.txt'),
                       '--report-sacct-file',str(directory/'report_accounting.txt')])
        else:
            run_manifest=json.loads((directory/'manifest.json').read_text())
            sample_rows=list(csv.DictReader(raw.splitlines(),delimiter='|'))
            report_row=next(r for r in csv.DictReader(report_raw.splitlines(),delimiter='|')
                            if r['JobIDRaw']==str(cell['report_job']))
            expected=reconcile_records(run_manifest,sample_rows,report_row)
            if json.loads((directory/'job_cost.json').read_text())!=expected:
                raise ValueError('existing reconciled costs differ from completed job records')
        inputs.append(directory);physical+=sample_cost+report_cost
    summary=root/'comparison'
    compare(inputs,reference,summary)
    save(summary/'study_costs.json',dict(reference_core_seconds=sum(totals.values()),
         repeated_workflows_core_seconds=physical,reference_job_costs=totals,
         reference_is_separate_from_policy_budgets=True,finish_job_id=manifest['finish_job'],
         finish_job_cost_pending_completion=True))
    manifest['status']='results_generated';save(root/'study.json',manifest)
    bundle=archive_results(root,manifest)
    flags=json.loads((summary/'comparison.json').read_text())
    print(f'STEP 8-9 RESULTS GENERATED; design_complete={flags["design_complete"]}; '
          f'all_costs_matched={flags["all_costs_matched"]}\nDownload: {bundle}')


def archive_results(root,manifest,bundle=None):
    # Compact deliverable; all raw CSVs and per-job provenance stay on CARC.
    bundle=Path(bundle) if bundle is not None else root/'step8_9_results.tar.gz'
    with tarfile.open(bundle,'w:gz') as tar:
        tar.add(root/'comparison',arcname='comparison')
        tar.add(root/'study.json',arcname='study.json')
        tar.add(Path(manifest['reference_root'])/'reference.json',arcname='reference.json')
        reference_root=Path(manifest['reference_root'])
        for name in ('manifest.json','timings.json','report_job.json'):
            if (reference_root/name).exists():
                tar.add(reference_root/name,arcname=f'reference_provenance/{name}')
        for name in ('configs','source','analysis'):
            if (reference_root/name).exists():
                tar.add(reference_root/name,arcname=f'reference_provenance/{name}')
        for record in root.glob('*_sacct.txt'):
            tar.add(record,arcname=f'accounting/{record.name}')
        for name in manifest['source_sha256']:
            tar.add(Path(manifest['source'])/name,arcname=f'source_snapshot/{name}')
        for cell in manifest['runs']:
            name=f"B{cell['budget']:g}_rep{cell['rep']}";directory=Path(cell['input'])
            files=['manifest.json','job_cost.json','frozen_plans.json','analysis/magnetization.csv','calibration.json']
            files += [str(p.relative_to(directory)) for p in (directory/'plans').glob('*.json')]
            files += [str(p.relative_to(directory)) for p in (directory/'pilot').glob('rep_*/run_*/pilot_config.json')]
            files += ['source/'+n for n in ('run_experiment.py','analyze_experiment.py','diagnostics.py',
                        'allocate_budget.py','reconcile_job_cost.py','diagnostics.json','commit.txt')]
            files += [p for p in ('cost_ledger.jsonl','report_job.json','sacct.txt','report_sacct.txt')
                      if (directory/p).exists()]
            files += [p for p in ('source/python-packages.txt','source/changes.patch',
                      'sample_accounting.txt','report_accounting.txt','calibration_model.json',
                      'analysis/blocking.json','analysis/metrics.json') if (directory/p).exists()]
            for file in files:
                tar.add(directory/file,arcname=f'runs/{name}/{file}')
    return bundle


def account(directory):
    root=Path(directory).resolve();manifest=json.loads((root/'study.json').read_text())
    raw,cost=accounting(manifest['finish_job'])
    path=root/'comparison/study_costs.json';totals=json.loads(path.read_text())
    totals.update(finish_core_seconds=cost,finish_job_cost_pending_completion=False,
        physical_study_core_seconds=totals['reference_core_seconds']+totals['repeated_workflows_core_seconds']+cost)
    save(path,totals);(root/'comparison/finish_sacct.txt').write_text(raw)
    print('Full study accounting:',totals['physical_study_core_seconds'],'core-seconds')
    print('Download:',archive_results(root,manifest))


def progress(manifest,states):
    jobs={j['role']:j['id'] for j in manifest['jobs']}
    def state(role):
        if role not in jobs:return 'NOT_SUBMITTED'
        value=states.get(jobs[role],('ACCOUNTING_PENDING',''))
        return value[0] if value[0]!='COMPLETED' or value[1]=='0:0' else 'FAILED_EXIT'
    rows=[]
    for cell in manifest['cells']:
        name=f"B{cell['budget']}_rep{cell['rep']}"
        sample_state=state('sample_'+name);report_state=state('report_'+name)
        rows.append(dict(budget=cell['budget'],rep=cell['rep'],sample=sample_state,report=report_state,
                         complete=sample_state=='COMPLETED' and report_state=='COMPLETED'))
    return dict(completed_runs=sum(r['complete'] for r in rows),total_runs=len(rows),rows=rows,
                submitted_jobs=len(jobs),reference_sample=state('reference_sample'),
                reference_report=state('reference_report'),finish=state('finish'))


def status(directory):
    root=Path(directory).resolve()
    for attempt in range(4):
        try:
            manifest=json.loads((root/'study.json').read_text());break
        except json.JSONDecodeError:
            if attempt==3:raise
            time.sleep(.1)
    result=progress(manifest,job_states([j['id'] for j in manifest['jobs']]))
    print(f"Experiments completed: {result['completed_runs']}/{result['total_runs']}; "
          f"jobs submitted: {result['submitted_jobs']}/23")
    print('Reference:',result['reference_sample'],'/',result['reference_report'])
    print(f"{'Budget':>7} {'Rep':>5} {'Sampling':>20} {'Reporting':>20}")
    for row in result['rows']:
        print(f"{row['budget']:>7} {row['rep']:>5} {row['sample']:>20} {row['report']:>20}")
    print('Final summary:',result['finish'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('submit','resume','finish','account','status'))
    ap.add_argument('--config',default='configs/step8_9.json')
    ap.add_argument('--out');ap.add_argument('--account');ap.add_argument('--study')
    ap.add_argument('--max-queued',type=int,default=4)
    ap.add_argument('--poll-seconds',type=int,default=15)
    args=ap.parse_args()
    if args.action=='submit':
        if not args.out or not args.account:ap.error('submit requires --out and --account')
        submit(args.config,args.out,args.account,max_queued=args.max_queued,poll_seconds=args.poll_seconds)
    elif args.action=='resume':
        if not args.study or not args.account:ap.error('resume requires --study and --account')
        resume(args.study,args.account,max_queued=args.max_queued,poll_seconds=args.poll_seconds)
    else:
        if not args.study:ap.error('finish requires --study')
        {'finish':finish,'account':account,'status':status}[args.action](args.study)


if __name__=='__main__':main()
