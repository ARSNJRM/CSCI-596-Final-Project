"""D regression checks for reference precision, immutable inputs and archives."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from analyze_experiment import reference_table
from compare_strategies import reference_sensitivity
from refine_reference import (prepare, schedule, verify, finish, account, prepare_repair,
                              composite_reference, terminal_accounting)
from run_reference import reference_plan, sample, report
from step8_9_study import archive_results, snapshot_hashes

ROOT = Path(__file__).resolve().parent.parent


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ReferenceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_unvalidated_reference_and_unrecorded_seeds_rejected(self):
        path = self.root/'reference.json'
        save(path,dict(validated=False))
        with self.assertRaisesRegex(ValueError,'checks must pass'):
            reference_table(path,{})
        save(path,dict(validated=True,master_seeds=[]))
        with self.assertRaisesRegex(ValueError,'unique recorded'):
            reference_table(path,{})

    def test_reference_noise_in_difference_is_linear_and_not_an_mse_floor(self):
        path = self.root/'ref.json'
        save(path,dict(validated=True,L=4,temperatures=[dict(temperature_id=0,T=2.,abs_m=.5,se=.02)]))
        points = [dict(budget=100,rep=rep,strategy=s,temperature_id=0,T=2.,abs_m=x)
                  for rep,values in [(1,(.4,.45,.48)),(2,(.6,.55,.56))]
                  for s,x in zip(('uniform','variance','aware'),values)]
        result = reference_sensitivity(points,path)
        aware = next(r for r in result['comparisons'] if r['strategy']=='aware')
        self.assertAlmostEqual(aware['mse_means']['aware'],(.02**2+.06**2)/2)
        self.assertAlmostEqual(aware['shared_reference_sd_of_difference'],2*.02*.02)
        before = copy.deepcopy(points)
        changed = json.loads(path.read_text())
        changed['temperatures'][0]['abs_m'] += .1
        save(path,changed)
        updated = reference_sensitivity(points,path)['comparisons'][-1]
        self.assertAlmostEqual(updated['paired_mse_difference_vs_uniform']-
                               aware['paired_mse_difference_vs_uniform'],-2*.1*.02)
        self.assertEqual(points,before)

    def test_published_sensitivity_reproduced(self):
        with (ROOT/'artifacts/step8_9/magnetization_runs.csv').open() as stream:
            points = [dict(budget=float(r['budget']),rep=int(r['rep']),strategy=r['strategy'],
                           temperature_id=int(r['temperature_id']),T=float(r['T']),abs_m=float(r['abs_m']))
                      for r in csv.DictReader(stream)]
        report = reference_sensitivity(points,ROOT/'artifacts/step8_9/reference.json')
        for budget,primary,short in [(120,21.83887393824665,-28.558813092504963),
                                      (240,54.9429992607738,-40.90601495227231)]:
            rows = {r['reference']:r for r in report['comparisons']
                    if r['budget']==budget and r['strategy']=='aware'}
            self.assertAlmostEqual(rows['primary']['reduction_vs_uniform_percent'],primary)
            self.assertAlmostEqual(rows['primary/length_0']['reduction_vs_uniform_percent'],short)
            self.assertFalse(rows['primary']['reference_precision_sufficient'])

    def test_fixed_targeted_lengths_and_independent_seeds(self):
        cfg = json.loads((ROOT/'configs/step8_9.json').read_text())
        previous = reference_plan(cfg,self.root/'old')
        cfg['reference'] = json.loads((ROOT/'configs/reference_refinement.json').read_text())['reference']
        jobs = reference_plan(cfg,self.root/'new')
        self.assertFalse({j['config']['master_seed'] for j in previous} &
                         {j['config']['master_seed'] for j in jobs})
        for job in jobs:
            for t in job['config']['temperatures']:
                expected = ([2000000,8000000] if t['temperature_id'] in (3,4,5) else [1000000,2000000])[job['level']]
                self.assertEqual(t['sweeps'],expected)
        cfg['reference']['temperature_lengths']['999']=[1,2]
        with self.assertRaisesRegex(ValueError,'unknown temperature'):
            reference_plan(cfg,self.root)

    @unittest.skipUnless(os.environ.get('D_TEST_BINARY'), 'set D_TEST_BINARY for the reference I/O integration')
    def test_reference_sampler_and_report_use_actual_per_temperature_counts(self):
        cfg=json.loads((ROOT/'configs/step8_9.json').read_text())
        cfg.update(ranks=1,threads=1)
        cfg['base']['L']=4
        cfg['reference'].update(lengths=[1000,2000],temperature_lengths={'3':[2000,4000]},
                                burnin_sweeps=200)
        config=self.root/'config.json'
        save(config,cfg)
        output=self.root/'reference'
        sample(config,os.environ['D_TEST_BINARY'],output,mode='direct')
        self.assertIn(report(output),(0,2))
        candidate=json.loads((output/'analysis/reference_candidate.json').read_text())
        by_id={r['temperature_id']:r for r in candidate['temperatures']}
        self.assertEqual(by_id[3]['lengths'],[2000,4000])
        self.assertEqual(by_id[0]['lengths'],[1000,2000])
        self.assertEqual(by_id[3]['chains_per_length'],4)
        if not candidate['validated']:
            self.assertFalse((output/'reference.json').exists())

    def study_fixture(self):
        study = self.root/'study'
        source = study/'source'
        for folder in ('scripts','configs','include','src'):
            (source/folder).mkdir(parents=True)
        (source/'src/ising.cpp').write_text('// frozen simulator')
        (source/'CMakeLists.txt').write_text('# frozen build')
        cfg = json.loads((ROOT/'configs/step8_9.json').read_text())
        ref = study/'reference'
        save(ref/'reference.json',dict(master_seeds=[11,12]))
        for name in ('manifest.json','timings.json','report_job.json'):
            save(ref/name,{})
        save(ref/'configs/chain.json',{})
        (ref/'source').mkdir()
        (ref/'source/python-packages.txt').write_text('numpy==2.4.6')
        (ref/'analysis').mkdir()
        runs=[]
        for budget in cfg['budgets']:
            for rep in cfg['reps']:
                run = study/f'B{budget}_rep{rep}'
                for name in ('manifest.json','job_cost.json','frozen_plans.json','analysis/magnetization.csv'):
                    save(run/name,{})
                save(run/'calibration.json',dict(master_seed=budget+rep))
                for s in ('uniform','variance','aware'):
                    save(run/f'plans/{s}.json',dict(master_seed=budget+rep+1))
                for name in ('run_experiment.py','analyze_experiment.py','diagnostics.py',
                             'allocate_budget.py','reconcile_job_cost.py','diagnostics.json','commit.txt',
                             'python-packages.txt','changes.patch'):
                    p = run/'source'/name
                    p.parent.mkdir(exist_ok=True)
                    p.write_text('frozen')
                runs.append(dict(budget=budget,rep=rep,input=str(run)))
        manifest=dict(config=cfg,status='results_generated',source=str(source),reference_root=str(ref),
                      source_sha256=snapshot_hashes(source),runs=runs)
        save(study/'study.json',manifest)
        save(study/'comparison/comparison.json',{})
        (study/'reference_sample_job_sacct.txt').write_text('accounting')
        return study,manifest

    def test_refinement_freezes_original_simulator_and_detects_tampering(self):
        study,manifest = self.study_fixture()
        root,new = prepare(study,self.root/'refined',ROOT/'configs/reference_refinement.json')
        self.assertEqual((Path(new['source'])/'src/ising.cpp').read_text(),'// frozen simulator')
        verify(new)
        (Path(manifest['runs'][0]['input'])/'calibration.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'original production'):
            verify(new)

    def test_only_three_reference_jobs_and_resume_does_not_resubmit(self):
        study,_ = self.study_fixture()
        root,manifest = prepare(study,self.root/'refined',ROOT/'configs/reference_refinement.json')
        commands=[]
        def submit(command):
            commands.append(command)
            return str(100+len(commands))
        options=dict(submitter=submit,queue_count=lambda:0,state_reader=lambda ids:{})
        schedule(root,manifest,'test-account',**options)
        self.assertEqual([j['role'] for j in manifest['jobs']],['sample','report','finish'])
        self.assertIn('--dependency=afterok:101',commands[1])
        self.assertIn('--dependency=afterok:102',commands[2])
        self.assertIn('--mem=16G',commands[1])
        self.assertFalse(any('carc_d_sample.sbatch' in ' '.join(c) for c in commands))
        schedule(root,manifest,'test-account',**options)
        self.assertEqual(len(commands),3)

    def test_partial_submission_resumes_once_and_failed_dependency_is_rejected(self):
        study,_ = self.study_fixture()
        root,manifest = prepare(study,self.root/'refined',ROOT/'configs/reference_refinement.json')
        calls=[]
        def first(command):
            calls.append(command)
            if len(calls)==2:
                raise RuntimeError('simulated Slurm failure')
            return '101'
        with self.assertRaisesRegex(RuntimeError,'simulated'):
            schedule(root,manifest,'test-account',submitter=first,queue_count=lambda:0,
                     state_reader=lambda ids:{})
        self.assertFalse((root/'.submission.lock').exists())
        saved=json.loads((root/'refinement.json').read_text())
        self.assertEqual(len(saved['jobs']),1)
        with self.assertRaisesRegex(ValueError,'predecessor 101 failed'):
            schedule(root,saved,'test-account',submitter=lambda c:'102',queue_count=lambda:0,
                     state_reader=lambda ids:{'101':('FAILED','1:0')})
        resumed=[]
        def retry(command):
            resumed.append(command)
            return str(102+len(resumed)-1)
        schedule(root,saved,'test-account',submitter=retry,queue_count=lambda:0,
                 state_reader=lambda ids:{'101':('COMPLETED','0:0')})
        self.assertEqual(len(resumed),2)
        self.assertFalse(any('carc_reference.sbatch' in ' '.join(c) and 'sample' in c for c in resumed))
        self.assertFalse(any('--dependency=afterok:101' in c for c in resumed))

    def test_compact_archive_keeps_reference_accounting_and_environment(self):
        study,manifest = self.study_fixture()
        bundle = archive_results(study,manifest,self.root/'archive.tar.gz')
        with tarfile.open(bundle) as archive:
            names = set(archive.getnames())
            self.assertIn('reference_provenance/source/python-packages.txt',names)
            self.assertIn('reference_provenance/configs/chain.json',names)
            self.assertIn('accounting/reference_sample_job_sacct.txt',names)
            self.assertIn('runs/B120_rep101/source/changes.patch',names)
            self.assertFalse(any('/chains/' in name for name in names))

    def repair_fixture(self):
        study,_=self.study_fixture()
        root,parent=prepare(study,self.root/'parent',ROOT/'configs/reference_refinement.json')
        reference=root/'reference'
        candidate=json.loads((ROOT/'artifacts/step8_9/reference.json').read_text())
        candidate['validated']=False
        candidate['checks']['8']['e']['accepted']=False
        candidate['checks']['8']['e']['groups']['length_1']['stable']=False
        candidate['master_seeds']=[12345678]
        save(reference/'analysis/reference_candidate.json',candidate)
        parent['reference_root']=str(reference)
        save(root/'refinement.json',parent)
        return root,parent,candidate

    def test_repair_freezes_only_failed_temperature_and_rejects_threshold_changes(self):
        parent,old,candidate=self.repair_fixture()
        root,new=prepare_repair(parent,self.root/'repair',ROOT/'configs/reference_repair.json')
        self.assertEqual([t['temperature_id'] for t in new['config']['base']['temperatures']],[8])
        self.assertEqual(new['config']['reference']['lengths'],[4000000,8000000])
        self.assertEqual(new['config']['reference']['blocking_relative_tolerance'],.2)
        self.assertEqual(new['repair_temperature_ids'],[8])
        self.assertFalse(candidate['validated'])
        verify(new)
        with self.assertRaisesRegex(ValueError,'fixed repair batch has already been attempted'):
            prepare_repair(root,self.root/'again',ROOT/'configs/reference_repair.json')
        settings=json.loads((ROOT/'configs/reference_repair.json').read_text())
        settings['reference']['blocking_relative_tolerance']=.21
        save(self.root/'looser.json',settings)
        with self.assertRaisesRegex(ValueError,'original acceptance thresholds'):
            prepare_repair(parent,self.root/'badrepair',self.root/'looser.json')
        self.assertFalse((self.root/'badrepair').exists())

    def test_composite_replaces_only_failed_endpoint_and_retains_failure_record(self):
        parent,old,candidate=self.repair_fixture()
        path=Path(old['reference_root'])/'analysis/reference_candidate.json'
        original=path.read_bytes()
        replacement=json.loads((ROOT/'artifacts/step8_9/reference.json').read_text())
        replacement['temperatures']=[dict(replacement['temperatures'][8],abs_m=.125)]
        replacement['checks']={'8':replacement['checks']['8']}
        replacement['master_seeds']=[98765432]
        save(self.root/'patch.json',replacement)
        combined=composite_reference(path,self.root/'patch.json',[8])
        self.assertTrue(combined['validated'])
        self.assertEqual(combined['temperatures'][:8],candidate['temperatures'][:8])
        self.assertEqual(combined['temperatures'][8]['abs_m'],.125)
        self.assertEqual(path.read_bytes(),original)
        self.assertFalse(combined['repair_provenance']['acceptance_thresholds_changed'])
        replacement['validated']=False
        save(self.root/'patch.json',replacement)
        with self.assertRaisesRegex(ValueError,'must pass all original checks'):
            composite_reference(path,self.root/'patch.json',[8])

    def test_failed_and_cancelled_attempts_are_included_in_physical_cost(self):
        raw='JobIDRaw|State|ExitCode|ElapsedRaw|AllocCPUS\n123|FAILED|2:0|27|1\n'
        with patch('refine_reference.subprocess.check_output',return_value=raw):
            self.assertEqual(terminal_accounting('123')[1],27)
        raw='JobIDRaw|State|ExitCode|ElapsedRaw|AllocCPUS\n124|CANCELLED by 1|0:0|0|1\n'
        with patch('refine_reference.subprocess.check_output',return_value=raw):
            self.assertEqual(terminal_accounting('124')[1],0)

    def test_followup_aggregates_all_retained_means_and_packages_without_production(self):
        study,manifest = self.study_fixture()
        reference = json.loads((ROOT/'artifacts/step8_9/reference.json').read_text())
        save(Path(manifest['reference_root'])/'reference.json', reference)
        with (ROOT/'artifacts/step8_9/magnetization_runs.csv').open() as stream:
            points=list(csv.DictReader(stream))
        with (ROOT/'artifacts/step8_9/runs.csv').open() as stream:
            costs=list(csv.DictReader(stream))
        for cell in manifest['runs']:
            run=Path(cell['input']); budget,rep=cell['budget'],cell['rep']
            cfg=dict(manifest['config'],budget_total=budget,
                     common_overhead_reserve_core_seconds=manifest['config']['budget_reserve_map'][str(budget)])
            save(run/'manifest.json',dict(status='production_complete',config=cfg,rep=rep))
            selected=[r for r in points if float(r['budget'])==budget and int(r['rep'])==rep]
            with (run/'analysis/magnetization.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(selected[0]))
                writer.writeheader();writer.writerows(selected)
            hashes={}
            for index,strategy in enumerate(('uniform','variance','aware')):
                save(run/f'plans/{strategy}.json',dict(master_seed=100000+rep*10+index,
                    temperatures=[dict(temperature_id=int(r['temperature_id']),sweeps=int(r['sweeps']))
                                  for r in selected if r['strategy']==strategy]))
                hashes[strategy]=hashlib.sha256((run/f'plans/{strategy}.json').read_bytes()).hexdigest()
            save(run/'frozen_plans.json',dict(sha256=hashes))
            save(run/'job_cost.json',dict(actual_core_seconds={r['strategy']:float(r['actual_core_seconds'])
                for r in costs if float(r['budget'])==budget and int(r['rep'])==rep}))
        root,new=prepare(study,self.root/'refined',ROOT/'configs/reference_refinement.json')
        newref=root/'new_reference'
        save(newref/'reference.json',reference)
        for name in ('manifest.json','timings.json','report_job.json'):
            save(newref/name,{})
        for name in ('configs','source','analysis'):
            (newref/name).mkdir()
        new.update(reference_root=str(newref),jobs=[dict(role=s,id=str(i+1))
                   for i,s in enumerate(('sample','report','finish'))],finish_job='3')
        save(root/'refinement.json',new)
        before={str(p):p.read_bytes() for cell in manifest['runs']
                for p in Path(cell['input']).rglob('*') if p.is_file()}
        with patch('refine_reference.accounting',return_value=('saved Slurm accounting',4)):
            finish(root)
            account(root)
        flags=json.loads((root/'comparison/comparison.json').read_text())
        self.assertTrue(flags['design_complete'])
        self.assertTrue(flags['all_costs_matched'])
        self.assertFalse(flags['reference_precision_sufficient'])
        totals=json.loads((root/'comparison/refinement_costs.json').read_text())
        self.assertEqual(totals['production_rerun_core_seconds'],0)
        self.assertEqual(totals['total_followup_core_seconds'],12)
        self.assertEqual(before,{p:Path(p).read_bytes() for p in before})
        with tarfile.open(root/'d_refined_results.tar.gz') as archive:
            self.assertIn('original_study.tar.gz',archive.getnames())
            self.assertIn('comparison/reference_sensitivity.json',archive.getnames())
            self.assertIn('accounting/finish_sacct.txt',archive.getnames())
        # Exercise the diagnostic-failure path without touching any production data.
        candidate=copy.deepcopy(reference)
        candidate['validated']=False
        candidate['checks']['8']['e']['accepted']=False
        candidate['checks']['8']['e']['groups']['length_1']['stable']=False
        candidate_path=newref/'analysis/reference_candidate.json'
        save(candidate_path,candidate)
        candidate_bytes=candidate_path.read_bytes()
        repaired_root,repaired=prepare_repair(root,self.root/'repair',ROOT/'configs/reference_repair.json')
        patchroot=repaired_root/'patch_reference'
        replacement=copy.deepcopy(reference)
        replacement['temperatures']=[replacement['temperatures'][8]]
        replacement['checks']={'8':replacement['checks']['8']}
        replacement['master_seeds']=[j['config']['master_seed'] for j in reference_plan(repaired['config'],patchroot)]
        save(patchroot/'reference.json',replacement)
        for name in ('manifest.json','timings.json','report_job.json'):
            save(patchroot/name,{})
        for name in ('configs','source','analysis'):
            (patchroot/name).mkdir()
        repaired.update(reference_root=str(patchroot),jobs=[dict(role=s,id=str(i+4))
            for i,s in enumerate(('sample','report','finish'))],finish_job='6')
        save(repaired_root/'refinement.json',repaired)
        with patch('refine_reference.accounting',return_value=('new completed accounting',4)), \
             patch('refine_reference.terminal_accounting',return_value=('prior terminal accounting',7)):
            finish(repaired_root)
            account(repaired_root)
        totals=json.loads((repaired_root/'comparison/refinement_costs.json').read_text())
        self.assertEqual(totals['prior_attempt_core_seconds'],21)
        self.assertEqual(totals['total_followup_core_seconds'],33)
        self.assertEqual(before,{p:Path(p).read_bytes() for p in before})
        self.assertEqual(candidate_path.read_bytes(),candidate_bytes)
        with tarfile.open(repaired_root/'d_refined_results.tar.gz') as archive:
            self.assertIn('prior_attempt/reference/analysis/reference_candidate.json',archive.getnames())
            self.assertIn('accounting/prior_report_sacct.txt',archive.getnames())
            self.assertIn('composite_reference.json',archive.getnames())


if __name__=='__main__':
    unittest.main()
