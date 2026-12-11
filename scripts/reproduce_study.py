#!/usr/bin/env python3
"""Reproduce the published strategy comparison and strong-scaling figures locally."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

import matplotlib
import numpy as np

from compare_strategies import compare
from plot_scaling import plot_scaling

DEFAULT_ARCHIVE = Path("artifacts/step8_9_refined/d_refined_results.tar.gz")
DEFAULT_SCALING = Path("artifacts/step10")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_table(path, keys):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(row[key] for key in keys): row for row in rows}
    if len(rows) != len(keyed):
        raise ValueError(f"{path}: duplicate rows for {keys}")
    return keyed


def verify_table(published, reproduced, name, keys, count):
    expected = read_table(published / name, keys)
    actual = read_table(reproduced / name, keys)
    if len(expected) != count or actual.keys() != expected.keys():
        raise ValueError(f"{name}: comparison does not reproduce the {count} published rows")
    for key, row in expected.items():
        if actual[key].keys() != row.keys():
            raise ValueError(f"{name}: comparison columns differ")
        for field, value in row.items():
            if field == "input":
                continue  # Each run's input path is relative to its execution environment.
            new_value = actual[key][field]
            if field in keys or value in {"True", "False"}:
                matches = new_value == value
            else:
                matches = math.isclose(float(new_value), float(value), rel_tol=1e-12, abs_tol=1e-15)
            if not matches:
                raise ValueError(f"{name} {key} {field}: published {value}, reproduced {new_value}")


def reproduce_comparison(archive, output):
    archive_hash = sha256(archive)
    verification = archive.with_name("verification.json")
    if verification.is_file() and json.loads(verification.read_text())["archive_sha256"] != archive_hash:
        raise ValueError("strategy archive SHA-256 differs from verification.json")

    with tarfile.open(archive) as stream:
        stream.extractall(output, filter="data")
    original = output / "original_study"
    original.mkdir()
    with tarfile.open(output / "original_study.tar.gz") as stream:
        stream.extractall(original, filter="data")

    study = json.loads((original / "study.json").read_text())
    runs = [original / "runs" / f"B{float(cell['budget']):g}_rep{cell['rep']}"
            for cell in study["runs"]]
    published = output / "comparison"
    reference = output / "composite_reference.json"
    flags = json.loads((published / "comparison.json").read_text())
    if sha256(reference) != flags["reference_sha256"]:
        raise ValueError("archived reference hash mismatch")

    output_comparison = output / "recomputed"
    compare(runs, reference, output_comparison,
            sensitivity_references=[("original", original / "reference.json")])
    verify_table(published, output_comparison, "runs.csv", ("budget", "rep", "strategy"), 30)
    verify_table(published, output_comparison, "summary.csv", ("budget", "strategy"), 6)
    print(f"Reproduced 30 policy runs and six aggregate rows from {len(runs)} paired repetitions.")
    return dict(archive_sha256=archive_hash, paired_repetitions=len(runs),
                matched_policy_rows=30, matched_summary_rows=6,
                reference_sha256=flags["reference_sha256"])


def reproduce_scaling(directory, output):
    provenance = json.loads((directory / "provenance.json").read_text())
    for filename, fingerprint in provenance["archive_sha256"].items():
        if sha256(directory / filename) != fingerprint:
            raise ValueError(f"Step 10 archive SHA-256 mismatch: {filename}")
    result_archive = directory / "strong_scaling.tar.gz"
    members = ("build-info.txt", "environment.txt", "scaling/study.json",
               "scaling/trials.csv", "scaling/summary.csv")
    with tarfile.open(result_archive) as archive:
        if sorted(archive.getnames()) != sorted(members):
            raise ValueError("Step 10 archive member list differs")
        for name in members:
            if archive.extractfile(name).read() != (directory / name).read_bytes():
                raise ValueError(f"{name} differs from the archived Discovery output")
    study = json.loads((directory / "scaling/study.json").read_text())
    if study["slurm_job_id"] != provenance["slurm_job_id"]:
        raise ValueError("Step 10 job ID differs from the recorded provenance")
    output.mkdir()
    summary = plot_scaling(directory / "scaling", output / "strong_scaling.png")
    rows = [dict(ranks=ranks, threads=threads, **values) for (ranks, threads), values in summary.items()]
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(slurm_job_id=study["slurm_job_id"], archives=provenance["archive_sha256"],
                matched_layouts=len(rows), verified_trials=sum(row["trials"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE,
                        help="strategy comparison archive")
    parser.add_argument("--scaling", type=Path, default=DEFAULT_SCALING,
                        help="directory containing the Step 10 archives and data")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True)
    result = dict(
        analysis="Recomputed from saved production means and timing records",
        python=sys.version.split()[0], numpy=np.__version__, matplotlib=matplotlib.__version__,
        strategy=reproduce_comparison(args.archive.resolve(), output / "strategy"),
        scaling=reproduce_scaling(args.scaling.resolve(), output / "scaling"))
    (output / "reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Reproduction verified. Report: {output / 'reproduction.json'}")


if __name__ == "__main__":
    main()
