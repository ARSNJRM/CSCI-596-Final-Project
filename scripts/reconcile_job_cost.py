#!/usr/bin/env python3
"""Reconcile a completed development job against Slurm's full allocation cost.

The residual outside the controller includes compilation, setup and reporting.
It is conservatively charged in full to every policy as common overhead. It is
not divided across policies and is never confused with busy-CPU task seconds.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

from run_experiment import save


def reconcile(manifest, records, report_record=None):
    job = str(manifest['slurm_job_id'])
    rows = [r for r in records if r['JobIDRaw'] == job]
    if len(rows) != 1 or rows[0]['State'] != 'COMPLETED' or rows[0]['ExitCode'] != '0:0':
        raise ValueError('need one completed successful top-level Slurm job record')
    row = rows[0]
    cores = int(row['AllocCPUS'])
    cfg = manifest['config']
    if cores != cfg['ranks'] * cfg['threads']:
        raise ValueError('Slurm allocation differs from controller configuration')
    full = cores * float(row['ElapsedRaw'])
    controller = manifest['physical_controller_core_seconds']
    # ElapsedRaw is integer seconds; tolerate at most one second of rounding.
    if full + cores < controller:
        raise ValueError('controller duration exceeds Slurm allocation duration')
    report_cost = 0.0
    report_cores = 0
    if report_record is not None:
        if (report_record['State'] != 'COMPLETED' or report_record['ExitCode'] != '0:0'
                or report_record['JobIDRaw'] == job or int(report_record['AllocCPUS']) != 1):
            raise ValueError('need a separate completed successful one-CPU reporting job')
        report_cores = 1
        report_cost = float(report_record['ElapsedRaw'])
    common = max(0.0, full - controller) + report_cost
    actual = {s: v + common for s, v in manifest['actual_core_seconds'].items()}
    return dict(slurm_record=row, physical_job_core_seconds=full,
                report_slurm_record=report_record, report_job_core_seconds=report_cost,
                physical_workflow_core_seconds=full + report_cost,
                physical_controller_core_seconds=controller,
                outside_controller_common_core_seconds=common,
                rounding_tolerance_core_seconds=cores + report_cores,
                charge_rule='full outside-controller setup/build/reporting cost charged to each policy',
                actual_core_seconds=actual,
                cost_matched={s: abs(v/cfg['budget_total']-1) <= cfg['cost_relative_tolerance']
                              for s, v in actual.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', required=True)
    ap.add_argument('--sacct-file', help='saved pipe-delimited sacct output; otherwise query live')
    ap.add_argument('--report-sacct-file', help='saved reporting-job accounting, for a split workflow')
    args = ap.parse_args(argv)
    root = Path(args.input)
    manifest = json.loads((root / 'manifest.json').read_text())
    if not manifest.get('slurm_job_id'):
        raise ValueError('local direct runs have no Slurm allocation to reconcile')
    if (root / 'job_cost.json').exists():
        raise FileExistsError('job_cost.json already exists; preserve the original reconciliation')
    raw = (Path(args.sacct_file).read_text() if args.sacct_file else
           subprocess.check_output(['sacct', '-j', str(manifest['slurm_job_id']), '-P',
                                    '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS'], text=True))
    report_row = None
    report_raw = None
    report_path = root / 'report_job.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if str(report['sample_job_id']) != str(manifest['slurm_job_id']):
            raise ValueError('report metadata belongs to another sampling job')
        report_raw = (Path(args.report_sacct_file).read_text() if args.report_sacct_file else
                      subprocess.check_output(['sacct', '-j', str(report['job_id']), '-P',
                          '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocCPUS'], text=True))
        matches = [r for r in csv.DictReader(report_raw.splitlines(), delimiter='|')
                   if r['JobIDRaw'] == str(report['job_id'])]
        if len(matches) != 1:
            raise ValueError('reporting-job accounting is not available yet')
        report_row = matches[0]
    elif args.report_sacct_file:
        raise ValueError('report_job.json is required with reporting-job accounting')
    result = reconcile(manifest, list(csv.DictReader(raw.splitlines(), delimiter='|')), report_row)
    (root / 'sacct.txt').write_text(raw)
    if report_raw is not None:
        (root / 'report_sacct.txt').write_text(report_raw)
    save(root / 'job_cost.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
