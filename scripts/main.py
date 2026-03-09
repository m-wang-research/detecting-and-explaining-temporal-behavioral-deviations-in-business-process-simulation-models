#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_NAME = "travel_agency_experiment_configs"
DEFAULT_GROUND_TRUTH_ID = "ground_truth"
DEFAULT_CTDD_BIN_SECONDS = 60
DEFAULT_CTDD_METHOD = "raw_minutes_wasserstein"
DEFAULT_REAL_SUMMARY_GROUPS = ("bpic12", "bpic17")

from assessment import (
    SyntheticEvaluationConfig,
    add_project_python_paths,
    discover_ground_truth_run_indices,
    ensure_runtime_env,
    load_yaml,
    parse_synthetic_experiment_ids,
    resolve_yaml_path,
    run_real_assessment,
    run_synthetic_assessment,
    write_repro_params,
)
from reports import build_time_reports




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the time assessment pipeline and figure generation using existing logs."
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=10,
        help="Number of runs to evaluate.",
    )
    parser.add_argument(
        "--catboost-iterations",
        type=int,
        default=50,
        help="Training iterations per run.",
    )
    parser.add_argument(
        "--catboost-depth",
        type=int,
        default=3,
        help="CatBoost tree depth (smaller is faster).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Training random seed shared by synthetic and real assessments.",
    )
    parser.add_argument(
        "--include-experiments",
        default="",
        help="Comma-separated experiment ids to run. Empty means all ids in config.",
    )
    parser.add_argument(
        "--synthetic-input-dir",
        help="Synthetic event log root, e.g. data/synthetic/travel_agency_simpn",
    )
    parser.add_argument(
        "--real-input-dir",
        help="Real data root containing bpic_2012/ and bpic_2017/.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Skip evaluation and generate figures only from the given report summaries.",
    )
    parser.add_argument(
        "--synthetic-report-xlsx",
        help="Synthetic report summary xlsx used by --report.",
    )
    parser.add_argument(
        "--real-bpic12-report-xlsx",
        help="Real BPIC12 report summary xlsx used by --report.",
    )
    parser.add_argument(
        "--real-bpic17-report-xlsx",
        help="Real BPIC17 report summary xlsx used by --report.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run synthetic evaluation and figures only.",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Run real evaluation and figures only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    execution_timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    add_project_python_paths(PROJECT_ROOT)

    configs_dir = PROJECT_ROOT / "scripts" / "configs"
    config_path = resolve_yaml_path(configs_dir, DEFAULT_CONFIG_NAME)
    config = load_yaml(config_path)

    eval_targets: set[str]
    if args.synthetic or args.real:
        eval_targets = set()
        if args.synthetic:
            eval_targets.add("synthetic")
        if args.real:
            eval_targets.add("real")
    else:
        eval_targets = {"synthetic", "real"}

    synthetic_input_dir: Path | None = None
    real_input_dir: Path | None = None
    event_logs_dir: Path | None = None
    synthetic_timestamp: str | None = None
    if not args.report and "synthetic" in eval_targets:
        if not args.synthetic_input_dir:
            raise ValueError("--synthetic-input-dir is required when running synthetic evaluation.")
        synthetic_input_dir = Path(args.synthetic_input_dir).expanduser().resolve()
        if not synthetic_input_dir.exists():
            raise FileNotFoundError(f"Synthetic input folder not found: {synthetic_input_dir}")
        event_logs_dir = synthetic_input_dir.parent
        synthetic_timestamp = synthetic_input_dir.name

    if not args.report and "real" in eval_targets:
        if not args.real_input_dir:
            raise ValueError("--real-input-dir is required when running real evaluation.")
        real_input_dir = Path(args.real_input_dir).expanduser().resolve()
        if not real_input_dir.exists():
            raise FileNotFoundError(f"Real input folder not found: {real_input_dir}")
        real_bpic12_dir = real_input_dir / "bpic_2012"
        real_bpic17_dir = real_input_dir / "bpic_2017"
        if not real_bpic12_dir.exists():
            raise FileNotFoundError(f"Missing real input folder: {real_bpic12_dir}")
        if not real_bpic17_dir.exists():
            raise FileNotFoundError(f"Missing real input folder: {real_bpic17_dir}")

    results_root = PROJECT_ROOT / "results"
    reports_dir = results_root / "reports"
    for d in [results_root, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    ensure_runtime_env(results_root)
    selected_groups = list(DEFAULT_REAL_SUMMARY_GROUPS)

    if args.report:
        synthetic_report = None
        if args.synthetic_report_xlsx:
            synthetic_report = Path(args.synthetic_report_xlsx).expanduser().resolve()
            if not synthetic_report.exists():
                raise FileNotFoundError(f"Synthetic report summary file not found: {synthetic_report}")
        real_report_files: list[Path] = []
        if args.real_bpic12_report_xlsx:
            p_real_bpic12 = Path(args.real_bpic12_report_xlsx).expanduser().resolve()
            if not p_real_bpic12.exists():
                raise FileNotFoundError(f"Real report summary file not found: {p_real_bpic12}")
            real_report_files.append(p_real_bpic12)
        if args.real_bpic17_report_xlsx:
            p_real_bpic17 = Path(args.real_bpic17_report_xlsx).expanduser().resolve()
            if not p_real_bpic17.exists():
                raise FileNotFoundError(f"Real report summary file not found: {p_real_bpic17}")
            real_report_files.append(p_real_bpic17)
        if synthetic_report is None and not real_report_files:
            raise ValueError(
                "--report requires at least one of --synthetic-report-xlsx, "
                "--real-bpic12-report-xlsx, or --real-bpic17-report-xlsx."
            )

        figures_dir = results_root / "figures" / execution_timestamp
        figures_dir.mkdir(parents=True, exist_ok=True)
        build_time_reports(
            summary_xlsx=synthetic_report,
            figures_dir=figures_dir,
            real_summary_files=real_report_files,
        )
        if synthetic_report is not None:
            print(f"[DONE] Synthetic Report: {synthetic_report}")
        for p_real in real_report_files:
            print(f"[DONE] Real Report: {p_real}")
        print(f"[DONE] Figures: {figures_dir}")
        return

    synthetic_eval_summary: Path | None = None
    synthetic_report_summary: Path | None = None
    real_eval_summaries: dict[str, Path] = {}
    real_report_summaries: dict[str, Path] = {}
    active_timestamp: str | None = None
    run_indices: list[int] = []
    experiment_ids: list[str] = []
    shared_assessment_config = SyntheticEvaluationConfig(
        catboost_iterations=int(args.catboost_iterations),
        catboost_depth=args.catboost_depth,
        random_seed=args.seed,
        ctdd_bin_seconds=DEFAULT_CTDD_BIN_SECONDS,
        ctdd_method=DEFAULT_CTDD_METHOD,
    )

    if "synthetic" in eval_targets:
        assert synthetic_timestamp is not None
        assert event_logs_dir is not None
        active_timestamp = synthetic_timestamp

        run_indices = discover_ground_truth_run_indices(
            event_logs_dir,
            timestamp=active_timestamp,
            ground_truth_id=DEFAULT_GROUND_TRUTH_ID,
        )
        if not run_indices:
            raise RuntimeError(
                f"No files found for timestamp={active_timestamp} in {event_logs_dir}."
            )
        available_runs = len(run_indices)
        if int(args.num_runs) > available_runs:
            raise ValueError(
                f"Requested runs={args.num_runs}, but only {available_runs} runs are available."
            )
        print(f"[INFO] runs={args.num_runs}")

        experiment_ids = parse_synthetic_experiment_ids(
            config,
            ground_truth_id=DEFAULT_GROUND_TRUTH_ID,
        )
        if args.include_experiments.strip():
            selected = {
                x.strip() for x in args.include_experiments.split(",") if x.strip()
            }
            experiment_ids = [exp_id for exp_id in experiment_ids if exp_id in selected]
        if not experiment_ids:
            raise ValueError("No experiment ids selected.")

    if "synthetic" in eval_targets:
        synthetic_eval_summary, synthetic_report_summary = run_synthetic_assessment(
            project_root=PROJECT_ROOT,
            results_root=results_root,
            event_logs_dir=event_logs_dir,
            reports_dir=reports_dir,
            active_timestamp=str(active_timestamp),
            ground_truth_id=DEFAULT_GROUND_TRUTH_ID,
            experiment_ids=experiment_ids,
            num_runs=int(args.num_runs),
            max_run_index=max(run_indices),
            output_timestamp=execution_timestamp,
            assessment_config=shared_assessment_config,
            synthetic_input_dir=str(synthetic_input_dir),
            real_input_dir=str(real_input_dir),
        )

    if "real" in eval_targets:
        real_eval_summaries, real_report_summaries = run_real_assessment(
            project_root=PROJECT_ROOT,
            results_root=results_root,
            reports_dir=reports_dir,
            real_bpic12_dir=real_bpic12_dir,
            real_bpic17_dir=real_bpic17_dir,
            output_timestamp=execution_timestamp,
            num_runs=int(args.num_runs),
            catboost_iterations=int(args.catboost_iterations),
            catboost_depth=args.catboost_depth,
            random_seed=args.seed,
            ctdd_bin_seconds=DEFAULT_CTDD_BIN_SECONDS,
            ctdd_method=DEFAULT_CTDD_METHOD,
            synthetic_input_dir=str(synthetic_input_dir),
            real_input_dir=str(real_input_dir),
        )

    if synthetic_report_summary is None and not real_report_summaries:
        raise FileNotFoundError(
            "No report summaries available for figure generation."
        )
    figures_dir = results_root / "figures" / execution_timestamp
    figures_dir.mkdir(parents=True, exist_ok=True)
    build_time_reports(
        summary_xlsx=synthetic_report_summary,
        figures_dir=figures_dir,
        real_summary_files=[real_report_summaries[g] for g in selected_groups if g in real_report_summaries],
    )

    print(f"[DONE] Execution timestamp: {execution_timestamp}")
    if active_timestamp is not None:
        print(f"[DONE] Synthetic Logs: {synthetic_input_dir}")
    if "real" in eval_targets:
        print(f"[DONE] Real Logs (bpic12): {real_bpic12_dir}")
        print(f"[DONE] Real Logs (bpic17): {real_bpic17_dir}")
    if synthetic_eval_summary is not None:
        print(f"[DONE] Synthetic Summary: {synthetic_eval_summary}")
    if synthetic_report_summary is not None:
        print(f"[DONE] Synthetic Report: {synthetic_report_summary}")
    for key in ["bpic12", "bpic17"]:
        if key in real_eval_summaries:
            print(f"[DONE] Real Summary ({key}): {real_eval_summaries[key]}")
        if key in real_report_summaries:
            print(f"[DONE] Real Report ({key}): {real_report_summaries[key]}")
    print(f"[DONE] Figures: {results_root / 'figures' / execution_timestamp}")
    repro_params = {
        "schema_version": "repro_v2",
        "execution": {
            "execution_timestamp": execution_timestamp,
            "config_name": DEFAULT_CONFIG_NAME,
        },
        "targets": {
            "synthetic": bool(args.synthetic),
            "real": bool(args.real),
            "report": bool(args.report),
            "skip_simulation": True,
        },
        "data": {
            "num_runs": int(args.num_runs),
            "include_experiments": args.include_experiments,
            "ground_truth_id": DEFAULT_GROUND_TRUTH_ID,
            "real_summary_groups": list(DEFAULT_REAL_SUMMARY_GROUPS),
            "synthetic_input_dir": str(synthetic_input_dir),
            "real_input_dir": str(real_input_dir),
        },
        "simulation": {
            "simulation_seed": None,
            "simulation_duration": None,
        },
        "training": {
            "seed": int(args.seed),
            "catboost_iterations": int(args.catboost_iterations),
            "catboost_depth": int(args.catboost_depth),
            "scoring": shared_assessment_config.scoring,
        },
        "assessment": {
            "window_size": shared_assessment_config.window_size,
            "train_ratio": float(shared_assessment_config.train_ratio),
            "shap_topk": int(shared_assessment_config.shap_topk),
            "enable_real_explanation": bool(shared_assessment_config.enable_real_explanation),
            "time_unit": shared_assessment_config.time_unit,
            "experiment_level": shared_assessment_config.experiment_level,
            "time_delete_feature_names": list(
                __import__(__package__ + '.assessment' if __package__ else 'assessment', fromlist=['TIME_DELETE_FEATURE_NAMES']).TIME_DELETE_FEATURE_NAMES
            ),
            "processing_feature_min_required_rule": "max(1, int(0.01 * W))",
            "internal_patterns_top_k_synthetic": 3,
            "internal_patterns_top_k_real": 5,
        },
        "distance": {
            "ctdd_bin_seconds": int(DEFAULT_CTDD_BIN_SECONDS),
            "ctdd_method": DEFAULT_CTDD_METHOD,
        },
    }
    write_repro_params(reports_dir, execution_timestamp, repro_params)


if __name__ == "__main__":
    main()
