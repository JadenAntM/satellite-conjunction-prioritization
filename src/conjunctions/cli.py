"""Project command line: preparation, dataset description, experiments, calibration and milestone exports."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import json
from pathlib import Path
import tomllib

from .archive import download_archive
from .data import prepare
from .experiment import run_experiment, summarize_run


def read_config(path):
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    required = ["cutoffs", "primary_cutoff", "information_sets", "families", "folds", "split_seed",
                "bootstrap_seed", "bootstrap_repeats", "budgets"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config is missing: {', '.join(missing)}")
    for key in ["primary_cutoff", "folds", "split_seed", "bootstrap_seed", "bootstrap_repeats"]:
        if not isinstance(config[key], int) or isinstance(config[key], bool):
            raise ValueError(f"{key} must be an integer")
    cutoffs = config["cutoffs"]
    if not cutoffs or len(set(cutoffs)) != len(cutoffs) or any(k not in (2, 3, 4) for k in cutoffs):
        raise ValueError("Use unique cutoffs drawn from 2, 3, 4 days")
    if config["primary_cutoff"] not in cutoffs:
        raise ValueError("Primary cutoff is absent from experiment cutoffs")
    if config["folds"] < 2:
        raise ValueError("Use at least two grouped folds")
    for key, choices in [("families", {"logistic", "random_forest", "hgb"}), ("information_sets", set("ABCD"))]:
        if not config[key] or len(set(config[key])) != len(config[key]) or not set(config[key]).issubset(choices):
            raise ValueError(f"Invalid {key}")
    if config["bootstrap_repeats"] < 100:
        raise ValueError("Use at least 100 bootstrap repeats")
    if not config["budgets"] or any(x not in (.01, .02, .05, .10) for x in config["budgets"]):
        raise ValueError("Supported budgets are 1%, 2%, 5% and 10%")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Satellite conjunction endpoint prioritization")
    parser.add_argument("--config", default="configs/default.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Fetch and verify the official ESA archive")
    download.add_argument("--directory", default="data/raw")
    prep = commands.add_parser("prepare", help="Construct matched cutoff-safe events and group folds")
    prep.add_argument("--archive", default="data/raw/esa_collision_dataset.zip")
    prep.add_argument("--output", default="data/processed")
    describe = commands.add_parser("describe", help="Export dataset/feature tables and figures from prepared data")
    describe.add_argument("--processed", default="data/processed")
    describe.add_argument("--output", required=True, help="New output directory; existing directories are protected")
    describe.add_argument("--archive", help="Optional verified archive, to also report event eligibility attrition")
    run = commands.add_parser("run", help="Fit the fixed experiment and summarize saved OOF predictions")
    run.add_argument("--processed", default="data/processed")
    run.add_argument("--results", default="results/runs")
    run.add_argument("--name", required=True)
    run.add_argument("--scheme", choices=["event", "mission"], default="event")
    report = commands.add_parser("report", help="Recompute metrics/curves from completed saved predictions")
    report.add_argument("--run", required=True)
    calibration = commands.add_parser("calibrate", help="Nested calibration for D at the primary cutoff")
    calibration.add_argument("--run", required=True)
    calibration.add_argument("--processed", default="data/processed")
    extend = commands.add_parser("extend", help="Final-report extensions (weighting, ablation, nested tuning, ensemble) on a run's folds")
    extend.add_argument("--run", required=True, help="Completed grouped event run whose folds and predictions are reused")
    extend.add_argument("--processed", default="data/processed")
    extend.add_argument("--name", required=True, help="New sibling run directory name")
    extend.add_argument("--parts", default="weighted,ablation,tuning,ensemble")
    milestone = commands.add_parser("milestone", help="Export report tables, figures, error analysis and an offline demo")
    milestone.add_argument("--run", required=True)
    milestone.add_argument("--output", required=True, help="New output directory; existing directories are protected")
    analysis = commands.add_parser("analyze", help="Final evaluation, subgroup errors, calibration and case studies")
    analysis.add_argument("--run", required=True)
    analysis.add_argument("--mission-run")
    analysis.add_argument("--extensions", nargs="*", default=[])
    analysis.add_argument("--processed")
    analysis.add_argument("--archive")
    analysis.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            print(download_archive(args.directory))
        elif args.command == "prepare":
            print(json.dumps(prepare(args.archive, args.output, read_config(args.config)), indent=2))
        elif args.command == "describe":
            from .describe import describe_dataset
            print(f"Dataset summary: {describe_dataset(args.processed, args.output, args.archive)}")
        elif args.command == "run":
            output = run_experiment(args.processed, args.results, args.name, read_config(args.config), args.scheme)
            summarize_run(output)
            print(f"Results: {output}")
        elif args.command == "report":
            summarize_run(args.run)
        elif args.command == "calibrate":
            from .calibration import calibrate_run
            calibrate_run(args.processed, args.run)
        elif args.command == "extend":
            from .extensions import run_extensions
            parts = [p.strip() for p in args.parts.split(",") if p.strip()]
            print(f"Extensions: {run_extensions(args.processed, args.run, args.name, parts)}")
        elif args.command == "milestone":
            from .milestone import export_milestone
            print(f"Milestone materials: {export_milestone(args.run, args.output)}")
        elif args.command == "analyze":
            from .final_analysis import export_final_analysis
            print(f"Final evaluation: {export_final_analysis(args.run, args.output, args.mission_run, args.extensions, args.processed, args.archive)}")
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"Error: {error}\n")
