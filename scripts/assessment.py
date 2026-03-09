from __future__ import annotations

"""Assessment pipeline for time data."""

import os
import shutil
import json
import tempfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import math
import re
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

# ---------------------------------------------------------------------------
# 1. Input and runtime helpers
# ---------------------------------------------------------------------------

TIME_DELETE_FEATURE_NAMES = [
    "arrival_hour",
    "arrival_hour_cv",
    "cycle_time",
    "cycle_time_cv",
    "waiting_mean",
    "waiting_p90",
    "throughput_window_activities",
    "throughput_window_cases",
    "wip_window_mid",
    "arrival_dow",
]


@dataclass(frozen=True)
class SyntheticEvaluationConfig:
    train_ratio: float = 0.7
    experiment_level: str = "advanced"
    scoring: str = "roc_auc"
    shap_topk: int = 30
    save_shap_json: bool = False
    enable_real_explanation: bool = True
    catboost_iterations: int = 120
    catboost_depth: int = 3
    random_seed: int = 0
    ctdd_bin_seconds: int = 60
    ctdd_method: str = "raw_minutes_wasserstein"
    time_unit: str = "s"
    window_size: int | str = "auto"


def add_project_python_paths(project_root: Path) -> None:
    paths = [
        project_root / "scripts" / "time",
        project_root / "external" / "log-distance-measures" / "src",
        project_root / "external" / "simpn",
    ]
    for path in paths:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def parse_synthetic_experiment_ids(
    config: dict,
    *,
    ground_truth_id: str = "ground_truth",
) -> list[str]:
    excluded = {"0", "baseline", ground_truth_id}
    experiment_ids: list[str] = []
    for item in config.get("experiment_configs", []):
        exp_id = item.get("id")
        if exp_id and exp_id not in excluded:
            experiment_ids.append(str(exp_id).strip())
    return experiment_ids


def resolve_yaml_path(configs_dir: Path, config_name: str) -> Path:
    suffix = ".yaml"
    filename = config_name if config_name.endswith(suffix) else f"{config_name}{suffix}"
    path = configs_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return path


def load_yaml(path: Path) -> dict:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def discover_ground_truth_run_indices(
    event_logs_dir: Path,
    *,
    timestamp: str,
    ground_truth_id: str = "ground_truth",
) -> list[int]:
    pattern = re.compile(rf"^{re.escape(ground_truth_id)}_(\d+)\.csv$")
    run_ids: list[int] = []
    gt_dir = event_logs_dir / timestamp / ground_truth_id
    for file_path in gt_dir.glob(f"{ground_truth_id}_*.csv"):
        match = pattern.match(file_path.name)
        if match:
            run_ids.append(int(match.group(1)))
    return sorted(set(run_ids))


def find_latest_report_summary(
    reports_dir: Path,
    *,
    domain: str,
    dataset_group: str | None = None,
) -> Path | None:
    if domain == "synthetic":
        candidates = sorted(reports_dir.glob("report_synthetic_*.xlsx"))
        return candidates[-1] if candidates else None
    if domain == "real" and dataset_group:
        candidates = sorted(reports_dir.glob(f"report_real_{dataset_group}_*.xlsx"))
        return candidates[-1] if candidates else None
    raise ValueError(f"Unsupported summary lookup domain={domain}, dataset_group={dataset_group}")


def ensure_runtime_env(results_root: Path) -> None:
    cache_dir = results_root / ".cache" / "matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))


def write_repro_params(reports_dir: Path, execution_timestamp: str, payload: dict) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    repro_path = reports_dir / f"repro_params_{execution_timestamp}.json"
    with repro_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return repro_path


# ---------------------------------------------------------------------------
# Shared numeric/runtime helpers
# ---------------------------------------------------------------------------


def _safe_float(value) -> float:
    if value is None:
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _auc_to_ds(values: pd.Series | np.ndarray | float) -> pd.Series:
    if np.isscalar(values):
        v = _safe_float(values)
        return float(2.0 * max(v - 0.5, 0.0)) if math.isfinite(v) else float("nan")
    v = pd.to_numeric(values, errors="coerce")
    return 2.0 * np.maximum(v - 0.5, 0.0)


def _conf_matrix_parts(payload: dict, key: str) -> tuple[int, int, int, int]:
    cm = payload.get(key, {}) if isinstance(payload, dict) else {}
    return (
        int(cm.get("tn", 0)),
        int(cm.get("fp", 0)),
        int(cm.get("fn", 0)),
        int(cm.get("tp", 0)),
    )


def _load_log_for_distance(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename_map = {
        "task": "activity",
        "Activity": "activity",
        "completion_time": "end_time",
        "Start_Time": "start_time",
        "End_Time": "end_time",
        "Resource": "resource",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    required = ["case_id", "activity", "start_time", "end_time", "resource"]
    for col in required:
        if col not in df.columns:
            df[col] = pd.NA
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df["end_time"] = pd.to_datetime(df["end_time"], utc=True, errors="coerce")
    return df.dropna(subset=["case_id", "start_time", "end_time"]).copy()


def _distance_metrics(
    ground_truth_path: Path,
    simulation_path: Path,
    *,
    ctdd_bin_seconds: int,
    ctdd_method: str,
) -> dict[str, float]:
    from log_distance_measures.absolute_event_distribution import (
        absolute_event_distribution_distance,
    )
    from log_distance_measures.case_arrival_distribution import (
        case_arrival_distribution_distance,
    )
    from log_distance_measures.circadian_event_distribution import (
        circadian_event_distribution_distance,
    )
    from log_distance_measures.config import EventLogIDs
    from log_distance_measures.cycle_time_distribution import (
        cycle_time_distribution_distance,
    )

    gt_df = _load_log_for_distance(ground_truth_path)
    sim_df = _load_log_for_distance(simulation_path)
    ids = EventLogIDs(
        case="case_id",
        activity="activity",
        start_time="start_time",
        end_time="end_time",
        resource="resource",
    )
    bin_seconds = max(1, int(ctdd_bin_seconds))
    ctdd_method_norm = str(ctdd_method or "").strip().lower()

    def _cycle_time_minutes(df: pd.DataFrame) -> np.ndarray:
        g = (
            df.groupby("case_id", as_index=False)
            .agg(start_min=("start_time", "min"), end_max=("end_time", "max"))
            .dropna()
        )
        if g.empty:
            return np.array([], dtype=float)
        vals = (g["end_max"] - g["start_min"]).dt.total_seconds() / 60.0
        vals = pd.to_numeric(vals, errors="coerce")
        vals = vals[np.isfinite(vals)]
        vals = vals[vals >= 0.0]
        return vals.to_numpy(dtype=float)

    if ctdd_method_norm == "raw_minutes_wasserstein":
        real_ct = _cycle_time_minutes(gt_df)
        sim_ct = _cycle_time_minutes(sim_df)
        if len(real_ct) == 0 or len(sim_ct) == 0:
            ctdd = float("nan")
        else:
            ctdd = _safe_float(wasserstein_distance(real_ct, sim_ct))
    else:
        ctdd = _safe_float(
            cycle_time_distribution_distance(
                gt_df,
                ids,
                sim_df,
                ids,
                bin_size=timedelta(seconds=bin_seconds),
            )
        )

    return {
        "case_arrival_distribution": _safe_float(
            case_arrival_distribution_distance(gt_df, ids, sim_df, ids)
        ),
        "cycle_time_distribution": ctdd,
        "absolute_event_distribution": _safe_float(
            absolute_event_distribution_distance(gt_df, ids, sim_df, ids)
        ),
        "circadian_event_distribution": _safe_float(
            circadian_event_distribution_distance(gt_df, ids, sim_df, ids)
        ),
    }


def _build_feature_ypred_stats(
    *,
    experiment_id: str,
    run_idx: int,
    df_test_with_all_features: pd.DataFrame,
    y_pred: list[int],
    context_profile: str = "default",
) -> list[dict]:
    if not y_pred:
        return []
    if len(y_pred) != len(df_test_with_all_features):
        return []

    df = df_test_with_all_features.copy().reset_index(drop=True)
    df["y_pred"] = y_pred
    if str(context_profile).strip().lower() == "time":
        metric_candidates = [
            "cycle_time",
            "processing_duration_answer_call_scale_median",
            "processing_duration_answer_call_scale_iqr",
            "inter_arrival_time_scale_median",
            "inter_arrival_time_scale_iqr",
            "processing_duration_answer_call_shape_tail",
            "inter_arrival_time_shape_tail",
            "resource_count",
        ]
    else:
        metric_candidates = [
            "cycle_time",
            "waiting_mean",
            "waiting_p90",
            "inter_arrival_time_mean",
            "throughput_window_cases",
            "wip_window_mid",
            "processing_duration_answer_call_scale_median",
            "processing_duration_answer_call_scale_iqr",
            "inter_arrival_time_scale_median",
            "inter_arrival_time_scale_iqr",
            "processing_duration_answer_call_shape_tail",
            "inter_arrival_time_shape_tail",
            "resource_count",
        ]
    metric_cols = [c for c in metric_candidates if c in df.columns]
    if not metric_cols:
        return []

    rows: list[dict] = []
    canonical_cycle_metric = None
    if "cycle_time" in metric_cols:
        canonical_cycle_metric = "cycle_time"
    else:
        for m in [
            "processing_duration_answer_call_scale_median",
            "inter_arrival_time_scale_median",
            "processing_duration_answer_call_scale_iqr",
            "inter_arrival_time_scale_iqr",
            "processing_duration_answer_call_shape_tail",
            "inter_arrival_time_shape_tail",
            "resource_count",
        ]:
            if m in metric_cols:
                canonical_cycle_metric = m
                break

    for y_value, grp in df.groupby("y_pred"):
        for metric in metric_cols:
            series = pd.to_numeric(grp[metric], errors="coerce").dropna()
            if series.empty:
                continue
            rec = {
                "experiment_id": experiment_id,
                "run_idx": int(run_idx),
                "y_pred": int(y_value),
                "metric": metric,
                "n_rows": int(len(series)),
                "mean": _safe_float(series.mean()),
                "std": _safe_float(series.std(ddof=1)),
                "min": _safe_float(series.min()),
                "max": _safe_float(series.max()),
                "p50": _safe_float(series.quantile(0.5)),
                "p90": _safe_float(series.quantile(0.9)),
            }
            rows.append(rec)
            if metric == canonical_cycle_metric and metric != "cycle_time":
                rec2 = dict(rec)
                rec2["metric"] = "cycle_time"
                rows.append(rec2)
    return rows


def _build_feature_label_stats(
    *,
    experiment_id: str,
    run_idx: int,
    df_with_features: pd.DataFrame,
) -> list[dict]:
    if "label" not in df_with_features.columns:
        return []

    df = df_with_features.copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])]
    if df.empty:
        return []

    ignore_cols = {
        "label",
        "case_id",
        "activity",
        "resource",
        "start_time",
        "end_time",
    }
    feature_cols = [c for c in df.columns if c not in ignore_cols]
    if not feature_cols:
        return []

    rows: list[dict] = []
    real = df[df["label"] == 0]
    sim = df[df["label"] == 1]
    if real.empty or sim.empty:
        return []

    for col in feature_cols:
        s_real = pd.to_numeric(real[col], errors="coerce").dropna()
        s_sim = pd.to_numeric(sim[col], errors="coerce").dropna()
        if s_real.empty or s_sim.empty:
            continue
        mean_real = _safe_float(s_real.mean())
        mean_sim = _safe_float(s_sim.mean())
        delta = _safe_float(mean_sim - mean_real)
        if np.isnan(delta):
            continue
        direction = 0 if abs(delta) < 1e-12 else (1 if delta > 0 else -1)
        rows.append(
            {
                "experiment_id": str(experiment_id),
                "run_idx": int(run_idx),
                "feature": str(col),
                "mean_real": mean_real,
                "mean_sim": mean_sim,
                "delta": delta,
                "direction": int(direction),
            }
        )
    return rows


def _build_feature_label_stats_wide(feature_label_run_df: pd.DataFrame) -> pd.DataFrame:
    if feature_label_run_df.empty:
        return pd.DataFrame(columns=["feature"])

    df = feature_label_run_df.copy()
    need = {"experiment_id", "feature", "mean_real", "mean_sim", "delta", "direction"}
    if not need.issubset(set(df.columns)):
        return pd.DataFrame(columns=["feature"])

    agg = (
        df.groupby(["experiment_id", "feature"], as_index=False)
        .agg(
            mean_real=("mean_real", "mean"),
            mean_sim=("mean_sim", "mean"),
            delta=("delta", "mean"),
            direction=("direction", "mean"),
        )
    )

    out = pd.DataFrame({"feature": sorted(agg["feature"].astype(str).unique().tolist())})
    for exp_id, sub in agg.groupby("experiment_id"):
        e = str(exp_id)
        tmp = sub.copy()
        tmp["feature"] = tmp["feature"].astype(str)
        part = tmp.rename(
            columns={
                "mean_real": f"{e}_mean_label0",
                "mean_sim": f"{e}_mean_label1",
                "delta": f"{e}_diff_1_minus_0",
                "direction": f"{e}_direction",
            }
        )[
            [
                "feature",
                f"{e}_mean_label0",
                f"{e}_mean_label1",
                f"{e}_diff_1_minus_0",
                f"{e}_direction",
            ]
        ]
        out = out.merge(part, on="feature", how="left")
    return out


def _build_feature_hierarchy_df(feature_hierarchy: dict | None) -> pd.DataFrame:
    if not isinstance(feature_hierarchy, dict):
        return pd.DataFrame(columns=["big_group", "feature"])
    rows: list[dict] = []
    for group in ["arrival", "processing", "resource"]:
        feats = feature_hierarchy.get(group, [])
        if not isinstance(feats, list):
            continue
        for feat in feats:
            feat_s = str(feat).strip()
            if not feat_s:
                continue
            rows.append({"big_group": group.capitalize(), "feature": feat_s})
    return pd.DataFrame(rows, columns=["big_group", "feature"])


def _build_subgroup_pca_loadings_from_mean(sample_pca_loadings_mean_df: pd.DataFrame) -> pd.DataFrame:
    if sample_pca_loadings_mean_df.empty:
        return pd.DataFrame(
            columns=[
                "experiment_name",
                "pc1_components_arrival",
                "pc1_components_processing",
                "pc1_components_resource",
            ]
        )
    out = pd.DataFrame()
    out["experiment_name"] = sample_pca_loadings_mean_df["experiment_name"].astype(str)
    out["pc1_components_arrival"] = sample_pca_loadings_mean_df.get("pc1_components_arrival_mean", "[]")
    out["pc1_components_processing"] = sample_pca_loadings_mean_df.get("pc1_components_processing_mean", "[]")
    out["pc1_components_resource"] = sample_pca_loadings_mean_df.get("pc1_components_resource_mean", "[]")
    return out


def _infer_bases_from_shap_col(col: str) -> set[str]:
    bases = {col}
    if "::" in col:
        bases.add(col.split("::")[-1])
    for prefix in ("num__", "avg::num__", "abs::num__", "avg::", "abs::"):
        if col.startswith(prefix):
            bases.add(col[len(prefix) :])
    return bases


def _build_feature_to_shap_mapping(
    feature_names: list[str],
    feature_hierarchy: dict,
) -> dict[str, list[int]]:
    if not feature_hierarchy:
        return {}

    base_to_idx: dict[str, list[int]] = {}
    for idx, col in enumerate(feature_names):
        for base in _infer_bases_from_shap_col(str(col)):
            base_to_idx.setdefault(base, []).append(idx)

    group_to_indices: dict[str, list[int]] = {}
    for group in ("arrival", "processing", "resource"):
        feats = feature_hierarchy.get(group, [])
        if not isinstance(feats, list):
            continue
        idxs: list[int] = []
        for feat in feats:
            feat_str = str(feat)
            candidates = [
                feat_str,
                f"num__{feat_str}",
                f"avg::num__{feat_str}",
                f"abs::num__{feat_str}",
            ]
            chosen: int | None = None
            for cand in candidates:
                if cand in feature_names:
                    chosen = feature_names.index(cand)
                    break
            if chosen is None:
                candidates_idx = base_to_idx.get(feat_str, [])
                if candidates_idx:
                    chosen = candidates_idx[0]
            if chosen is not None:
                idxs.append(chosen)
        if idxs:
            group_to_indices[group] = sorted(set(idxs))
    return group_to_indices


def _filter_group_to_indices_by_valid_direction(
    *,
    feature_names: list[str],
    group_to_indices: dict[str, list[int]],
    valid_direction_features: set[str],
) -> dict[str, list[int]]:
    if not group_to_indices or not valid_direction_features:
        return {}

    filtered_group_to_indices: dict[str, list[int]] = {}
    for group_name, feature_indices in group_to_indices.items():
        kept_indices: list[int] = []
        for feature_idx in feature_indices:
            if feature_idx >= len(feature_names):
                continue
            inferred_bases = {
                _normalize_feature_key(base_name)
                for base_name in _infer_bases_from_shap_col(str(feature_names[feature_idx]))
            }
            if inferred_bases & valid_direction_features:
                kept_indices.append(int(feature_idx))
        if kept_indices:
            filtered_group_to_indices[group_name] = sorted(set(kept_indices))
    return filtered_group_to_indices


def _compute_group_importance_from_shap(
    shap_values: np.ndarray,
    group_to_indices: dict[str, list[int]],
) -> dict[str, float]:
    out: dict[str, float] = {}
    if shap_values.size == 0:
        return out
    for group, idxs in group_to_indices.items():
        if not idxs:
            continue
        arr = np.abs(shap_values[:, idxs])
        if arr.size == 0:
            continue
        k = min(3, arr.shape[1])
        if k <= 0:
            continue
        topk_means = np.sort(arr, axis=1)[:, -k:].mean(axis=1)
        out[group] = _safe_float(np.mean(topk_means))
    return out


def _compute_sample_pca_rows(
    *,
    experiment_id: str,
    run_idx: int,
    shap_values: np.ndarray,
    feature_names: list[str],
    group_to_indices: dict[str, list[int]],
) -> list[dict]:
    from sklearn.decomposition import PCA

    rows_loadings: list[dict] = []
    for group, idxs in group_to_indices.items():
        if not idxs:
            continue
        X = shap_values[:, idxs]
        n_samples, n_features = X.shape
        if n_features < 1 or n_samples < 2 or np.all(np.isclose(X.var(axis=0), 0.0)):
            components = np.array([], dtype=float)
        else:
            pca = PCA(n_components=1)
            pca.fit(X)
            components = np.asarray(pca.components_[0], dtype=float).ravel()
            if components.size > 0:
                max_idx = int(np.argmax(np.abs(components)))
                if components[max_idx] < 0:
                    components = -components

        comp_str = (
            "[" + ",".join(f"{v:.6g}" for v in components) + "]"
            if components.size > 0
            else "[]"
        )
        feat_names_group = [str(feature_names[i]) for i in idxs if i < len(feature_names)]
        rows_loadings.append(
            {
                "experiment_id": experiment_id,
                "run_idx": int(run_idx),
                "subgroup": group,
                "n_samples": int(n_samples),
                "n_features": int(n_features),
                "pc1_components": comp_str,
                "feature_list": "[" + ",".join(feat_names_group) + "]",
            }
        )
    return rows_loadings


def _extract_factor(exp_id: str, pattern: str) -> float | None:
    m = re.search(pattern, str(exp_id))
    if not m:
        return None
    token = m.group(1).replace("p", ".")
    try:
        return float(token)
    except ValueError:
        return None


def _setting_code_map(experiment_ids: list[str]) -> pd.DataFrame:
    rows: list[dict] = []

    proc_mean = [
        (exp_id, _extract_factor(exp_id, r"P_MEAN_(.+)$"))
        for exp_id in experiment_ids
        if "P_MEAN_" in exp_id
    ]
    proc_mean = [(e, v) for e, v in proc_mean if v is not None]
    proc_mean.sort(key=lambda x: x[1])

    arr_mean = [
        (exp_id, _extract_factor(exp_id, r"A_MEAN_(.+)$"))
        for exp_id in experiment_ids
        if "A_MEAN_" in exp_id
    ]
    arr_mean = [(e, v) for e, v in arr_mean if v is not None]
    arr_mean.sort(key=lambda x: x[1])

    cap = [
        (exp_id, _extract_factor(exp_id, r"R_CAP_(.+)$"))
        for exp_id in experiment_ids
        if "R_CAP_" in exp_id
    ]
    cap = [(e, v) for e, v in cap if v is not None]
    cap.sort(key=lambda x: x[1])

    for exp_id in experiment_ids:
        if exp_id == "BASELINE_0":
            code = "SBASE"
            order = 999
            group = "baseline"
        elif "A_SHAPE" in exp_id:
            code = "SA5"
            order = 10
            group = "arrival_shape"
        elif "P_SHAPE" in exp_id:
            code = "SP5"
            order = 20
            group = "processing_shape"
        elif exp_id == "AR_A1p5_R0p5":
            code = "SAR"
            order = 300
            group = "arrival_resource"
        elif exp_id == "AP_A1p5_P1p5":
            code = "SAP"
            order = 301
            group = "arrival_processing"
        elif "R_CAP" in exp_id:
            rank = next((i + 1 for i, (e, _) in enumerate(cap) if e == exp_id), 1)
            code = f"SR{rank}"
            order = 30 + rank
            group = "resource"
        elif "P_MEAN" in exp_id:
            rank = next((i + 1 for i, (e, _) in enumerate(proc_mean) if e == exp_id), 1)
            code = f"SP{rank}"
            order = 100 + rank
            group = "processing_mean"
        elif "A_MEAN" in exp_id:
            rank = next((i + 1 for i, (e, _) in enumerate(arr_mean) if e == exp_id), 1)
            code = f"SA{rank}"
            order = 200 + rank
            group = "arrival_mean"
        else:
            code = exp_id
            order = 500
            group = "other"

        rows.append(
            {
                "experiment_id": exp_id,
                "setting_code": code,
                "setting_group": group,
                "plot_order": int(order),
                "is_baseline": int(code == "SBASE"),
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(["plot_order", "setting_code"]).reset_index(drop=True)


def _build_cycle_time_profile_stats(ypred_df: pd.DataFrame, code_df: pd.DataFrame) -> pd.DataFrame:
    if ypred_df.empty:
        return pd.DataFrame(
            columns=[
                "setting_code",
                "experiment_id",
                "plot_order",
                "is_baseline",
                "y_pred",
                "ct_mean",
                "ct_std",
                "ct_min",
                "ct_median",
                "ct_max",
                "ct_p90",
            ]
        )

    preferred_metrics = [
        "cycle_time",
        "processing_duration_answer_call_scale_median",
        "inter_arrival_time_scale_median",
        "processing_duration_answer_call_scale_iqr",
        "inter_arrival_time_scale_iqr",
        "processing_duration_answer_call_shape_tail",
        "inter_arrival_time_shape_tail",
        "resource_count",
    ]
    selected_metric = None
    for m in preferred_metrics:
        if (ypred_df["metric"] == m).any():
            selected_metric = m
            break
    if selected_metric is None:
        metrics = [str(x) for x in ypred_df.get("metric", pd.Series(dtype=str)).dropna().unique().tolist()]
        if not metrics:
            return pd.DataFrame()
        selected_metric = metrics[0]

    ct = ypred_df[ypred_df["metric"] == selected_metric].copy()
    if ct.empty:
        return pd.DataFrame()

    grouped = (
        ct.groupby(["experiment_id", "y_pred"], as_index=False)
        .agg(
            ct_mean=("mean", "mean"),
            ct_std=("std", "mean"),
            ct_min=("min", "mean"),
            ct_median=("p50", "mean"),
            ct_max=("max", "mean"),
            ct_p90=("p90", "mean"),
        )
    )
    grouped["metric_used"] = str(selected_metric)
    out = grouped.merge(code_df, on="experiment_id", how="left")
    out = out[
        [
            "setting_code",
            "experiment_id",
            "plot_order",
            "is_baseline",
            "y_pred",
            "ct_mean",
            "ct_std",
            "ct_min",
            "ct_median",
            "ct_max",
            "ct_p90",
            "metric_used",
        ]
    ]
    return out.sort_values(["plot_order", "setting_code", "y_pred"]).reset_index(drop=True)


def _build_aspect_attribution_runs(group_imp_run_df: pd.DataFrame) -> pd.DataFrame:
    if group_imp_run_df.empty:
        return pd.DataFrame()

    df = group_imp_run_df.copy()
    need = ["experiment_id", "run_idx", "group_imp_arrival", "group_imp_processing", "group_imp_resource"]
    if not set(need).issubset(df.columns):
        return pd.DataFrame()
    vals = df[["group_imp_arrival", "group_imp_processing", "group_imp_resource"]].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0.0)

    rank_vals = vals.to_numpy(dtype=float)
    ranks = np.zeros_like(rank_vals)
    for i in range(rank_vals.shape[0]):
        order = np.argsort(-rank_vals[i])
        out_rank = np.empty_like(order)
        out_rank[order] = np.arange(1, len(order) + 1)
        ranks[i] = out_rank

    out = df.copy()
    out["experiment_name"] = out["experiment_id"].astype(str)
    out["run_name"] = out["run_idx"].astype(str)
    out["rank_group_imp_arrival"] = ranks[:, 0]
    out["rank_group_imp_processing"] = ranks[:, 1]
    out["rank_group_imp_resource"] = ranks[:, 2]

    def _changed_flags(exp_id: str) -> tuple[int, int, int]:
        experiment_name = str(exp_id)
        ca = int(experiment_name.startswith("A_") or experiment_name in {"AR_A1p5_R0p5", "AP_A1p5_P1p5"})
        cp = int(experiment_name.startswith("P_") or experiment_name == "AP_A1p5_P1p5")
        cr = int(experiment_name.startswith("R_") or experiment_name == "AR_A1p5_R0p5")
        return ca, cp, cr

    out["same_setting_arrival_as_baseline"] = out["experiment_id"].apply(lambda x: 1 - _changed_flags(x)[0])
    out["same_setting_processing_as_baseline"] = out["experiment_id"].apply(lambda x: 1 - _changed_flags(x)[1])
    out["same_setting_resource_as_baseline"] = out["experiment_id"].apply(lambda x: 1 - _changed_flags(x)[2])
    out = out.sort_values(["experiment_name", "experiment_id", "run_idx"]).reset_index(drop=True)

    return out


def _parse_float_list_cell(value: object) -> list[float]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip()
    s = s.strip("[]")
    if not s:
        return []
    out: list[float] = []
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


def _parse_str_list_cell(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    s = str(value).strip()
    s = s.strip("[]")
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _average_sample_pca_loadings(sample_pca_loadings_df: pd.DataFrame) -> pd.DataFrame:
    if sample_pca_loadings_df.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for exp_id, sub_exp in sample_pca_loadings_df.groupby("experiment_id"):
        row: dict[str, object] = {"experiment_name": str(exp_id), "experiment_id": str(exp_id)}
        for subgroup in ["arrival", "processing", "resource"]:
            sub = sub_exp[sub_exp["subgroup"].astype(str) == subgroup]
            if sub.empty:
                row[f"pc1_components_{subgroup}_mean"] = "[]"
                row[f"features_{subgroup}_mean"] = "[]"
                continue
            vectors: list[np.ndarray] = []
            features_ref: list[str] | None = None
            for _, rr in sub.iterrows():
                feats = _parse_str_list_cell(rr.get("feature_list"))
                comps = _parse_float_list_cell(rr.get("pc1_components"))
                n = min(len(feats), len(comps))
                if n == 0:
                    continue
                feats = feats[:n]
                vec = np.asarray(comps[:n], dtype=float)
                if features_ref is None:
                    features_ref = feats
                elif feats != features_ref:
                    continue
                vectors.append(vec)
            if not vectors or features_ref is None:
                row[f"pc1_components_{subgroup}_mean"] = "[]"
                row[f"features_{subgroup}_mean"] = "[]"
            else:
                mean_vec = np.mean(np.stack(vectors, axis=0), axis=0)
                row[f"pc1_components_{subgroup}_mean"] = (
                    "[" + ",".join(f"{float(v):.6g}" for v in mean_vec.tolist()) + "]"
                )
                row[f"features_{subgroup}_mean"] = "[" + ",".join(features_ref) + "]"
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["experiment_name", "experiment_id"]).reset_index(drop=True)


def _normalize_feature_key(name: object) -> str:
    s = str(name)
    for prefix in ("avg::num__", "abs::num__", "num__", "avg::", "abs::"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    return s.strip()


def _build_direction_lookup_from_wide(feature_label_wide_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    if feature_label_wide_df.empty or "feature" not in feature_label_wide_df.columns:
        return {}
    out: dict[tuple[str, str], float] = {}
    dcols = [c for c in feature_label_wide_df.columns if str(c).lower().endswith("_direction")]
    for _, row in feature_label_wide_df.iterrows():
        feat = _normalize_feature_key(row.get("feature"))
        if not feat:
            continue
        for dc in dcols:
            exp = str(dc)[: -len("_direction")]
            val = pd.to_numeric(row.get(dc), errors="coerce")
            if pd.isna(val):
                continue
            out[(exp, feat)] = float(val)
    return out


def _build_internal_patterns_long(
    *,
    subgroup_pca_loadings_df: pd.DataFrame,
    feature_hierarchy_df: pd.DataFrame,
    feature_label_wide_df: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    if subgroup_pca_loadings_df.empty or feature_hierarchy_df.empty:
        return pd.DataFrame(
            columns=["experiment_name", "aspect", "feature_name", "share", "direction", "rank"]
        )

    feat_map: dict[str, list[str]] = {"arrival": [], "processing": [], "resource": []}
    if {"big_group", "feature"}.issubset(set(feature_hierarchy_df.columns)):
        for _, rr in feature_hierarchy_df.iterrows():
            grp = str(rr.get("big_group", "")).strip().lower()
            feat = str(rr.get("feature", "")).strip()
            if not feat:
                continue
            if "arrival" in grp:
                feat_map["arrival"].append(feat)
            elif "processing" in grp:
                feat_map["processing"].append(feat)
            elif "resource" in grp:
                feat_map["resource"].append(feat)

    dir_map = _build_direction_lookup_from_wide(feature_label_wide_df)
    rows: list[dict] = []

    for _, row in subgroup_pca_loadings_df.iterrows():
        exp = str(row.get("experiment_name", row.get("experiment_id", ""))).strip()
        if not exp:
            continue
        for aspect, col in [
            ("arrival", "pc1_components_arrival"),
            ("processing", "pc1_components_processing"),
            ("resource", "pc1_components_resource"),
        ]:
            if col not in subgroup_pca_loadings_df.columns:
                continue
            vec = _parse_float_list_cell(row.get(col))
            feats = feat_map.get(aspect, [])
            if not vec or not feats:
                continue
            n = min(len(vec), len(feats))
            vec = np.asarray(vec[:n], dtype=float)
            feats = feats[:n]
            abs_vec = np.abs(vec)
            den = float(abs_vec.sum())
            if not np.isfinite(den) or den <= 0:
                continue
            keep_idx = np.argsort(-abs_vec)[: max(1, int(top_k))]
            rank = 1
            kept_abs = 0.0
            for idx in keep_idx:
                feat = str(feats[int(idx)])
                key = _normalize_feature_key(feat)
                d = dir_map.get((exp, key), np.nan)
                rows.append(
                    {
                        "experiment_name": exp,
                        "aspect": aspect,
                        "feature_name": feat,
                        "share": float(abs(vec[int(idx)]) / den),
                        "direction": d,
                        "rank": int(rank),
                    }
                )
                kept_abs += float(abs(vec[int(idx)]))
                rank += 1
            others = float(den - kept_abs)
            if others > 0:
                rows.append(
                    {
                        "experiment_name": exp,
                        "aspect": aspect,
                        "feature_name": "Others",
                        "share": others / den,
                        "direction": np.nan,
                        "rank": 999,
                    }
                )
    if not rows:
        return pd.DataFrame(
            columns=["experiment_name", "aspect", "feature_name", "share", "direction", "rank"]
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Result builders
# ---------------------------------------------------------------------------

def run_synthetic_assessment_core(
    *,
    project_root: Path,
    results_root: Path,
    event_logs_dir: Path,
    active_timestamp: str,
    ground_truth_id: str,
    experiment_ids: list[str],
    num_runs: int,
    max_run_index: int,
    delete_feature_names: list[str] | None = None,
    assessment_config: SyntheticEvaluationConfig | None = None,
    context_profile: str = "default",
    internal_patterns_top_k: int = 3,
) -> dict[str, pd.DataFrame]:
    add_project_python_paths(project_root)
    config = assessment_config or SyntheticEvaluationConfig()
    drop_cols = set(delete_feature_names or TIME_DELETE_FEATURE_NAMES)

    from feature_extraction import extract_features
    from preparation import prepare_logs_with_time_split
    from training import train

    run_rows: list[dict] = []
    ypred_rows: list[dict] = []
    group_imp_run_rows: list[dict] = []
    sample_pca_loadings_rows: list[dict] = []
    feature_label_test_rows: list[dict] = []
    feature_hierarchy_snapshot: dict | None = None
    gt_feature_cache: dict = {}

    max_runs_to_use = min(int(num_runs), int(max_run_index) + 1)
    for exp_id in experiment_ids:
        exp_prepare = 0.0
        exp_train = 0.0
        exp_total = 0.0
        exp_runs = 0
        exp_ds_values: list[float] = []
        exp_train_rows_total = 0
        exp_test_rows_total = 0
        for run_idx in range(max_runs_to_use):
            gt_path = (
                event_logs_dir
                / active_timestamp
                / ground_truth_id
                / f"{ground_truth_id}_{run_idx}.csv"
            )
            sim_path = event_logs_dir / active_timestamp / exp_id / f"{exp_id}_{run_idx}.csv"
            if not gt_path.exists() or sim_path is None or not sim_path.exists():
                continue
            t_run_start = perf_counter()

            data_paths = {
                "ground_truth": {"path": str(gt_path)},
                "simulation": {"path": str(sim_path)},
            }
            t0 = perf_counter()
            prepared_logs = prepare_logs_with_time_split(
                data_paths=data_paths,
                train_ratio=config.train_ratio,
            )
            t_prepare = perf_counter() - t0
            gt_train_log = prepared_logs["ground_truth_train"]
            gt_test_log = prepared_logs["ground_truth_test"]
            sim_train_log = prepared_logs["simulation_train"]
            sim_test_log = prepared_logs["simulation_test"]

            split_case_counts = {
                "ground_truth_train": int(gt_train_log["case_id"].nunique()) if "case_id" in gt_train_log.columns else 0,
                "ground_truth_test": int(gt_test_log["case_id"].nunique()) if "case_id" in gt_test_log.columns else 0,
                "simulation_train": int(sim_train_log["case_id"].nunique()) if "case_id" in sim_train_log.columns else 0,
                "simulation_test": int(sim_test_log["case_id"].nunique()) if "case_id" in sim_test_log.columns else 0,
            }
            empty_splits = [name for name, count in split_case_counts.items() if count == 0]
            if empty_splits:
                raise RuntimeError(
                    "Empty split after time-based alignment. "
                    f"experiment={exp_id} run={run_idx} empty={empty_splits} "
                    f"gt_path={gt_path} sim_path={sim_path} counts={split_case_counts}"
                )

            gt_train_cases = split_case_counts["ground_truth_train"]
            gt_test_cases = split_case_counts["ground_truth_test"]
            window_key = int(config.window_size) if isinstance(config.window_size, int) else str(config.window_size)
            gt_cache_key = (
                str(gt_path),
                str(config.experiment_level),
                float(config.train_ratio),
                window_key,
                str(config.time_unit),
                gt_train_cases,
                gt_test_cases,
            )
            if gt_cache_key in gt_feature_cache:
                cached = gt_feature_cache[gt_cache_key]
                df_gt_train_feat = cached["df_gt_train_feat"].copy()
                df_gt_test_feat = cached["df_gt_test_feat"].copy()
                feature_hierarchy = cached["feature_hierarchy"]
            else:
                df_gt_train_feat, feature_hierarchy = extract_features(
                    df=gt_train_log,
                    experiment_level=config.experiment_level,
                    fit_multiple_distributions=False,
                    window_size=config.window_size,
                    time_unit=config.time_unit,
                )
                df_gt_test_feat, _ = extract_features(
                    df=gt_test_log,
                    experiment_level=config.experiment_level,
                    fit_multiple_distributions=False,
                    window_size=config.window_size,
                    time_unit=config.time_unit,
                )
                gt_feature_cache[gt_cache_key] = {
                    "df_gt_train_feat": df_gt_train_feat.copy(),
                    "df_gt_test_feat": df_gt_test_feat.copy(),
                    "feature_hierarchy": feature_hierarchy,
                }

            df_sim_train_feat, _ = extract_features(
                df=sim_train_log,
                experiment_level=config.experiment_level,
                fit_multiple_distributions=False,
                window_size=config.window_size,
                time_unit=config.time_unit,
            )
            df_sim_test_feat, _ = extract_features(
                df=sim_test_log,
                experiment_level=config.experiment_level,
                fit_multiple_distributions=False,
                window_size=config.window_size,
                time_unit=config.time_unit,
            )

            if feature_hierarchy_snapshot is None and isinstance(feature_hierarchy, dict):
                feature_hierarchy_snapshot = feature_hierarchy

            df_gt_train_feat["label"] = 0
            df_sim_train_feat["label"] = 1
            df_train = pd.concat([df_gt_train_feat, df_sim_train_feat], ignore_index=True)

            df_gt_test_feat["label"] = 0
            df_sim_test_feat["label"] = 1
            df_test = pd.concat([df_gt_test_feat, df_sim_test_feat], ignore_index=True)

            common_cols = sorted(set(df_train.columns) & set(df_test.columns))
            kept_cols = []
            for c in common_cols:
                s_train = df_train[c]
                s_test = df_test[c]
                if s_train.notna().any() or s_test.notna().any():
                    kept_cols.append(c)
            df_train = df_train[kept_cols].copy()
            df_test = df_test[kept_cols].copy()

            df_test_for_stats = df_test.copy()

            to_drop = [c for c in drop_cols if c in df_train.columns]
            if to_drop:
                df_train = df_train.drop(columns=to_drop, errors="ignore")
                df_test = df_test.drop(columns=to_drop, errors="ignore")

            t0 = perf_counter()
            train_payload = train(
                base_path=str(results_root),
                df_train=df_train,
                df_test=df_test,
                scoring=config.scoring,
                shap_topk=config.shap_topk,
                save_shap_json=config.save_shap_json,
                return_shap_payload=config.enable_real_explanation,
                catboost_iterations=config.catboost_iterations,
                catboost_depth=config.catboost_depth,
                random_seed=config.random_seed,
                setting_group_tag=exp_id,
                feature_hierarchy=feature_hierarchy,
            )
            t_train = perf_counter() - t0

            t0 = perf_counter()
            distances = _distance_metrics(
                gt_path,
                sim_path,
                ctdd_bin_seconds=config.ctdd_bin_seconds,
                ctdd_method=config.ctdd_method,
            )

            tr = train_payload.get("training", {})
            te = train_payload.get("tests", {}).get("test", {})
            tr_tn, tr_fp, tr_fn, tr_tp = _conf_matrix_parts(tr, "train_confusion_matrix")
            te_tn, te_fp, te_fn, te_tp = _conf_matrix_parts(te, "test_confusion_matrix")
            train_rows = int(tr.get("size", 0))
            test_rows = int(te.get("size", 0))
            auc_test = _safe_float(te.get("test_auc"))

            run_rows.append(
                {
                    "timestamp": active_timestamp,
                    "experiment_id": exp_id,
                    "run_idx": int(run_idx),
                    "train_rows": train_rows,
                    "test_rows": test_rows,
                    "auc_train_cv": _safe_float(tr.get("train_auc")),
                    "auc_train_in_sample": _safe_float(tr.get("train_auc_in_sample")),
                    "auc_test": auc_test,
                    "f1_train_weighted": _safe_float(tr.get("train_weighted_f1")),
                    "f1_test_weighted": _safe_float(te.get("test_weighted_f1")),
                    "threshold": _safe_float(tr.get("best_threshold")),
                    "tn_train": tr_tn,
                    "fp_train": tr_fp,
                    "fn_train": tr_fn,
                    "tp_train": tr_tp,
                    "tn_test": te_tn,
                    "fp_test": te_fp,
                    "fn_test": te_fn,
                    "tp_test": te_tp,
                    **distances,
                }
            )

            ypred_rows.extend(
                _build_feature_ypred_stats(
                    experiment_id=exp_id,
                    run_idx=run_idx,
                    df_test_with_all_features=df_test_for_stats,
                    y_pred=te.get("test_pred", []),
                    context_profile=context_profile,
                )
            )
            run_feature_label_rows = _build_feature_label_stats(
                experiment_id=exp_id,
                run_idx=run_idx,
                df_with_features=df_test_for_stats,
            )
            feature_label_test_rows.extend(run_feature_label_rows)
            if config.enable_real_explanation:
                t0 = perf_counter()
                shap_payload = te.get("test_shap_payload", {})
                shap_values = np.array(shap_payload.get("shap_values", []), dtype=float)
                feature_names = [str(x) for x in shap_payload.get("feature_names", [])]
                if shap_values.ndim == 2 and shap_values.size > 0 and feature_names:
                    valid_direction_features = {
                        _normalize_feature_key(row.get("feature"))
                        for row in run_feature_label_rows
                        if str(row.get("feature", "")).strip()
                    }
                    group_to_indices = _build_feature_to_shap_mapping(
                        feature_names=feature_names,
                        feature_hierarchy=feature_hierarchy,
                    )
                    group_to_indices = _filter_group_to_indices_by_valid_direction(
                        feature_names=feature_names,
                        group_to_indices=group_to_indices,
                        valid_direction_features=valid_direction_features,
                    )
                    if group_to_indices:
                        group_imp = _compute_group_importance_from_shap(
                            shap_values=shap_values,
                            group_to_indices=group_to_indices,
                        )
                        if group_imp:
                            group_imp_run_rows.append(
                                {
                                    "experiment_id": exp_id,
                                    "run_idx": int(run_idx),
                                    "group_imp_arrival": _safe_float(group_imp.get("arrival")),
                                    "group_imp_processing": _safe_float(group_imp.get("processing")),
                                    "group_imp_resource": _safe_float(group_imp.get("resource")),
                                }
                            )
                        pca_loading_rows = _compute_sample_pca_rows(
                            experiment_id=exp_id,
                            run_idx=run_idx,
                            shap_values=shap_values,
                            feature_names=feature_names,
                            group_to_indices=group_to_indices,
                        )
                        sample_pca_loadings_rows.extend(pca_loading_rows)

            t_run_total = perf_counter() - t_run_start
            exp_prepare += float(t_prepare)
            exp_train += float(t_train)
            exp_total += float(t_run_total)
            exp_runs += 1
            exp_train_rows_total += train_rows
            exp_test_rows_total += test_rows
            if pd.notna(auc_test):
                exp_ds_values.append(float(_auc_to_ds(float(auc_test))))
        if exp_runs > 0:
            mean_ds = float(np.mean(exp_ds_values)) if exp_ds_values else float("nan")
            mean_train_rows = exp_train_rows_total / exp_runs
            mean_test_rows = exp_test_rows_total / exp_runs
            print(
                "[SUMMARY] "
                f"experiment={exp_id} runs={exp_runs} "
                f"ds={mean_ds:.2f} "
                f"samples(train/test)={mean_train_rows:.0f}/{mean_test_rows:.0f} "
                f"prepare={exp_prepare:.2f}s train={exp_train:.2f}s "
                f"total={exp_total:.2f}s"
            )

    if not run_rows:
        raise RuntimeError(
            "No valid run pairs found. Check experiment ids, timestamp, and event log files."
        )

    run_df = pd.DataFrame(run_rows).sort_values(["experiment_id", "run_idx"])
    ypred_df = (
        pd.DataFrame(ypred_rows).sort_values(["experiment_id", "run_idx", "y_pred", "metric"])
        if ypred_rows
        else pd.DataFrame(
            columns=[
                "experiment_id",
                "run_idx",
                "y_pred",
                "metric",
                "n_rows",
                "mean",
                "std",
                "min",
                "max",
                "p50",
                "p90",
            ]
        )
    )

    code_df = _setting_code_map(sorted(run_df["experiment_id"].unique().tolist()))
    cycle_time_profile_df = _build_cycle_time_profile_stats(ypred_df, code_df)
    group_imp_run_df = (
        pd.DataFrame(group_imp_run_rows).sort_values(["experiment_id", "run_idx"])
        if group_imp_run_rows
        else pd.DataFrame(
            columns=[
                "experiment_id",
                "run_idx",
                "group_imp_arrival",
                "group_imp_processing",
                "group_imp_resource",
            ]
        )
    )
    group_imp_df = _build_aspect_attribution_runs(group_imp_run_df)
    sample_pca_loadings_df = (
        pd.DataFrame(sample_pca_loadings_rows).sort_values(
            ["experiment_id", "run_idx", "subgroup"]
        )
        if sample_pca_loadings_rows
        else pd.DataFrame(
            columns=[
                "experiment_id",
                "run_idx",
                "subgroup",
                "n_samples",
                "n_features",
                "pc1_components",
                "feature_list",
            ]
        )
    )
    averaged_pca_loadings_df = _average_sample_pca_loadings(sample_pca_loadings_df)
    subgroup_pca_loadings_df = _build_subgroup_pca_loadings_from_mean(averaged_pca_loadings_df)
    feature_hierarchy_df = _build_feature_hierarchy_df(feature_hierarchy_snapshot)
    feature_label_test_run_df = (
        pd.DataFrame(feature_label_test_rows).sort_values(["experiment_id", "run_idx", "feature"])
        if feature_label_test_rows
        else pd.DataFrame(
            columns=[
                "experiment_id",
                "run_idx",
                "feature",
                "mean_real",
                "mean_sim",
                "delta",
                "direction",
            ]
        )
    )
    feature_label_test_wide_df = _build_feature_label_stats_wide(feature_label_test_run_df)
    internal_patterns_long_df = _build_internal_patterns_long(
        subgroup_pca_loadings_df=subgroup_pca_loadings_df,
        feature_hierarchy_df=feature_hierarchy_df,
        feature_label_wide_df=feature_label_test_wide_df,
        top_k=internal_patterns_top_k,
    )

    return {
        "Run_Details": run_df,
        "Feature_yPred_Stats": ypred_df,
        "Group_Importance": group_imp_df,
        "Cycle_Time_Profile": cycle_time_profile_df,
        "Internal_Patterns_Long": internal_patterns_long_df,
    }


# ---------------------------------------------------------------------------
# 3. Summary writers
# ---------------------------------------------------------------------------

def _write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return path


def _build_meta(
    *,
    domain: str,
    dataset_group: str,
    output_timestamp: str,
    source_timestamp: str = "",
    synthetic_input_dir: str = "",
    real_input_dir: str = "",
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "summary_kind": "assessment",
                "domain": domain,
                "dataset_group": dataset_group,
                "output_timestamp": output_timestamp,
                "source_timestamp": source_timestamp,
                "synthetic_input_dir": synthetic_input_dir,
                "real_input_dir": real_input_dir,
                "schema_version": "v2_report_ready",
            }
        ]
    )


def _normalize_detection_metrics(run_details: pd.DataFrame, *, domain: str, dataset_group: str) -> pd.DataFrame:
    need = {
        "experiment_id",
        "run_idx",
        "auc_test",
        "case_arrival_distribution",
        "cycle_time_distribution",
        "absolute_event_distribution",
        "circadian_event_distribution",
    }
    if not need.issubset(set(run_details.columns)):
        raise ValueError(f"Run_Details missing columns: {sorted(need - set(run_details.columns))}")
    df = run_details.copy()
    df["DS"] = _auc_to_ds(df["auc_test"])
    metric_map = {
        "DS": "DS",
        "case_arrival_distribution": "CADD",
        "cycle_time_distribution": "CTDD",
        "absolute_event_distribution": "AEDD",
        "circadian_event_distribution": "CEDD",
    }
    rows = []
    for src, name in metric_map.items():
        rows.append(
            pd.DataFrame(
                {
                    "domain": domain,
                    "dataset_group": dataset_group,
                    "experiment_id": df["experiment_id"].astype(str),
                    "setting_code": df["experiment_id"].astype(str),
                    "run_idx": pd.to_numeric(df["run_idx"], errors="coerce").astype("Int64"),
                    "metric_name": name,
                    "metric_value": pd.to_numeric(df[src], errors="coerce"),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _normalize_cycle_time(cycle_time_profile: pd.DataFrame, *, domain: str, dataset_group: str) -> pd.DataFrame:
    need = {"experiment_id", "setting_code", "y_pred", "ct_mean", "ct_std", "ct_min", "ct_median", "ct_max"}
    if not need.issubset(set(cycle_time_profile.columns)):
        raise ValueError(f"Cycle_Time_Profile missing columns: {sorted(need - set(cycle_time_profile.columns))}")
    rows = []
    stat_map = {
        "ct_mean": "ct_mean",
        "ct_std": "ct_std",
        "ct_min": "ct_min",
        "ct_median": "ct_median",
        "ct_max": "ct_max",
    }
    for src, stat_name in stat_map.items():
        rows.append(
            pd.DataFrame(
                {
                    "domain": domain,
                    "dataset_group": dataset_group,
                    "experiment_id": cycle_time_profile["experiment_id"].astype(str),
                    "setting_code": cycle_time_profile["setting_code"].astype(str),
                    "run_idx": pd.Series([pd.NA] * len(cycle_time_profile), dtype="Int64"),
                    "y_pred": pd.to_numeric(cycle_time_profile["y_pred"], errors="coerce").astype("Int64"),
                    "stat_name": stat_name,
                    "stat_value": pd.to_numeric(cycle_time_profile[src], errors="coerce"),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _normalize_aspect_attribution(group_imp: pd.DataFrame, *, domain: str, dataset_group: str) -> pd.DataFrame:
    need = {
        "experiment_id",
        "run_idx",
        "rank_group_imp_arrival",
        "rank_group_imp_processing",
        "rank_group_imp_resource",
    }
    if not need.issubset(set(group_imp.columns)):
        raise ValueError(f"Group_Importance missing columns: {sorted(need - set(group_imp.columns))}")
    rows = []
    aspect_map = {
        "arrival": ("rank_group_imp_arrival", "same_setting_arrival_as_baseline"),
        "processing": ("rank_group_imp_processing", "same_setting_processing_as_baseline"),
        "resource": ("rank_group_imp_resource", "same_setting_resource_as_baseline"),
    }
    for aspect, (rank_col, flag_col) in aspect_map.items():
        is_manipulated = None
        if flag_col in group_imp.columns:
            is_manipulated = 1 - pd.to_numeric(group_imp[flag_col], errors="coerce")
        rows.append(
            pd.DataFrame(
                {
                    "domain": domain,
                    "dataset_group": dataset_group,
                    "experiment_id": group_imp["experiment_id"].astype(str),
                    "setting_code": group_imp["experiment_id"].astype(str),
                    "run_idx": pd.to_numeric(group_imp["run_idx"], errors="coerce").astype("Int64"),
                    "aspect": aspect,
                    "rank_value": pd.to_numeric(group_imp[rank_col], errors="coerce"),
                    "is_manipulated": is_manipulated,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _normalize_internal_patterns(internal_df: pd.DataFrame, *, domain: str, dataset_group: str) -> pd.DataFrame:
    need = {"experiment_name", "aspect", "feature_name", "share", "direction", "rank"}
    if not need.issubset(set(internal_df.columns)):
        raise ValueError(f"Internal_Patterns_Long missing columns: {sorted(need - set(internal_df.columns))}")
    out = internal_df.copy()
    out = out.rename(columns={"experiment_name": "experiment_id"})
    out["domain"] = domain
    out["dataset_group"] = dataset_group
    out["setting_code"] = out["experiment_id"].astype(str)
    return out[["domain", "dataset_group", "experiment_id", "setting_code", "aspect", "feature_name", "share", "direction", "rank"]].copy()


def _write_domain_summaries(
    *,
    domain: str,
    dataset_group: str,
    core_tables: dict[str, pd.DataFrame],
    reports_dir: Path,
    output_timestamp: str,
    source_timestamp: str,
    synthetic_input_dir: str = "",
    real_input_dir: str = "",
) -> tuple[Path, Path]:
    run_details = core_tables["Run_Details"]
    feature_ypred = core_tables["Feature_yPred_Stats"]
    group_imp = core_tables["Group_Importance"]
    internal_df = core_tables["Internal_Patterns_Long"]
    cycle_time_profile = core_tables["Cycle_Time_Profile"]
    name_stub = domain if domain == "synthetic" else f"{domain}_{dataset_group}"

    eval_path = reports_dir / f"summary_{name_stub}_{output_timestamp}.xlsx"
    report_path = reports_dir / f"report_{name_stub}_{output_timestamp}.xlsx"
    meta = _build_meta(
        domain=domain,
        dataset_group=dataset_group,
        output_timestamp=output_timestamp,
        source_timestamp=source_timestamp,
        synthetic_input_dir=synthetic_input_dir,
        real_input_dir=real_input_dir,
    )
    _write_excel(
        eval_path,
        {
            "Meta": meta,
            "Run_Details": run_details,
            "Feature_yPred_Stats": feature_ypred,
            "Group_Importance": group_imp,
            "Internal_Patterns_Long": internal_df,
        },
    )
    _write_excel(
        report_path,
        {
            "Meta": meta,
            "Detection_Metrics": _normalize_detection_metrics(run_details, domain=domain, dataset_group=dataset_group),
            "Cycle_Time_By_Label": _normalize_cycle_time(cycle_time_profile, domain=domain, dataset_group=dataset_group),
            "Aspect_Attribution": _normalize_aspect_attribution(group_imp, domain=domain, dataset_group=dataset_group),
            "Intra_Aspect_Patterns": _normalize_internal_patterns(internal_df, domain=domain, dataset_group=dataset_group),
        },
    )
    return eval_path, report_path


# ---------------------------------------------------------------------------
# Real-data adapters
# ---------------------------------------------------------------------------

def _extract_run_idx(name: str) -> int | None:
    stem = Path(name).stem
    tail = stem.split("_")[-1]
    try:
        return int(tail)
    except ValueError:
        return None


def _prepare_local_event_log_view(
    *,
    dataset_root: Path,
    dataset_tag: str,
    execution_timestamp: str,
    tmp_root: Path,
    num_runs: int,
) -> tuple[Path, str, list[str], int]:
    ts_dir = tmp_root / dataset_tag / execution_timestamp
    gt_dir = ts_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    gt_candidates = sorted(dataset_root.glob("*_test.csv"))
    if not gt_candidates:
        raise FileNotFoundError(f"No *_test.csv found under {dataset_root}")
    gt_file = gt_candidates[0]

    method_dirs = [p for p in sorted(dataset_root.iterdir()) if p.is_dir() and p.name.lower().endswith(("simod", "serviceminer"))]
    if not method_dirs:
        raise FileNotFoundError(f"No SIMOD/ServiceMiner folders found under {dataset_root}")

    experiment_files: dict[str, dict[int, Path]] = {}
    for method_dir in method_dirs:
        exp_id = method_dir.name.replace("bpic_", "BPIC_").replace("serviceminer", "ServiceMiner")
        idx_to_file: dict[int, Path] = {}
        for csv_path in sorted(method_dir.glob("*.csv")):
            ridx = _extract_run_idx(csv_path.name)
            if ridx is not None:
                idx_to_file[ridx] = csv_path
        if idx_to_file:
            experiment_files[exp_id] = idx_to_file

    if not experiment_files:
        raise RuntimeError(f"No run-indexed simulation csv files found under {dataset_root}")

    run_sets = [set(v.keys()) for v in experiment_files.values()]
    common_runs = sorted(set.intersection(*run_sets)) if run_sets else []
    if not common_runs:
        raise RuntimeError(f"No common run indices across methods under {dataset_root}")
    if int(num_runs) > len(common_runs):
        raise ValueError(f"Requested num_runs={num_runs} but only {len(common_runs)} common runs are available under {dataset_root}")
    selected_runs = common_runs[: int(num_runs)]

    for ridx in selected_runs:
        dst = gt_dir / f"ground_truth_{ridx}.csv"
        if dst.exists():
            dst.unlink()
        os.symlink(gt_file.resolve(), dst)

    experiment_ids: list[str] = []
    for exp_id, idx_map in experiment_files.items():
        exp_dir = ts_dir / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        experiment_ids.append(exp_id)
        for ridx in selected_runs:
            dst = exp_dir / f"{exp_id}_{ridx}.csv"
            if dst.exists():
                dst.unlink()
            os.symlink(idx_map[ridx].resolve(), dst)

    return tmp_root / dataset_tag, execution_timestamp, sorted(experiment_ids), max(selected_runs)


def _canonical_real_experiment_name(value: str) -> str:
    low = str(value).lower()
    if "2012" in low or "bpic12" in low:
        dataset = "BPIC12"
    elif "2017" in low or "bpic17" in low:
        dataset = "BPIC17"
    else:
        dataset = "REAL"
    if "simod" in low:
        tool = "SIMOD"
    elif "serviceminer" in low or "service_miner" in low:
        tool = "ServiceMiner"
    else:
        tool = str(value)
    return f"{dataset}_{tool}"


def _normalize_real_core_tables(*, core_tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    def canonicalize(df: pd.DataFrame, column: str) -> pd.DataFrame:
        normalized_df = df.copy()
        normalized_df[column] = normalized_df[column].astype(str).map(_canonical_real_experiment_name)
        return normalized_df

    run_details = canonicalize(core_tables["Run_Details"], "experiment_id")
    feature_ypred = canonicalize(core_tables["Feature_yPred_Stats"], "experiment_id")
    group_imp = canonicalize(core_tables["Group_Importance"], "experiment_id")

    cycle_time_profile = core_tables["Cycle_Time_Profile"].copy()
    cycle_time_profile["experiment_id"] = cycle_time_profile["experiment_id"].astype(str).map(_canonical_real_experiment_name)
    cycle_time_profile["setting_code"] = cycle_time_profile["experiment_id"]

    internal_df = core_tables["Internal_Patterns_Long"].copy()
    internal_df["experiment_name"] = internal_df["experiment_name"].astype(str).map(_canonical_real_experiment_name)

    return {
        "Run_Details": run_details,
        "Feature_yPred_Stats": feature_ypred,
        "Group_Importance": group_imp,
        "Cycle_Time_Profile": cycle_time_profile,
        "Internal_Patterns_Long": internal_df,
    }


# ---------------------------------------------------------------------------
# Public pipeline entry points
# ---------------------------------------------------------------------------

def run_synthetic_assessment(
    *,
    project_root: Path,
    results_root: Path,
    event_logs_dir: Path,
    reports_dir: Path,
    active_timestamp: str,
    ground_truth_id: str,
    experiment_ids: list[str],
    num_runs: int,
    max_run_index: int,
    output_timestamp: str,
    assessment_config: SyntheticEvaluationConfig,
    synthetic_input_dir: str = "",
    real_input_dir: str = "",
) -> tuple[Path, Path]:
    core_tables = run_synthetic_assessment_core(
        project_root=project_root,
        results_root=results_root,
        event_logs_dir=event_logs_dir,
        active_timestamp=active_timestamp,
        ground_truth_id=ground_truth_id,
        experiment_ids=experiment_ids,
        num_runs=num_runs,
        max_run_index=max_run_index,
        context_profile="time",
        assessment_config=assessment_config,
        internal_patterns_top_k=3,
    )
    return _write_domain_summaries(
        domain="synthetic",
        dataset_group="synthetic",
        core_tables=core_tables,
        reports_dir=reports_dir,
        output_timestamp=output_timestamp,
        source_timestamp=active_timestamp,
        synthetic_input_dir=synthetic_input_dir,
        real_input_dir=real_input_dir,
    )


def run_real_assessment(
    *,
    project_root: Path,
    results_root: Path,
    reports_dir: Path,
    real_bpic12_dir: Path,
    real_bpic17_dir: Path,
    output_timestamp: str,
    num_runs: int,
    catboost_iterations: int,
    catboost_depth: int,
    random_seed: int,
    ctdd_bin_seconds: int,
    ctdd_method: str,
    synthetic_input_dir: str = "",
    real_input_dir: str = "",
) -> tuple[dict[str, Path], dict[str, Path]]:
    tmp_root = Path(
        tempfile.mkdtemp(
            prefix=f".tmp_real_eval_{output_timestamp}_",
            dir=str(results_root),
        )
    )
    dataset_specs = {
        "bpic12": real_bpic12_dir,
        "bpic17": real_bpic17_dir,
    }
    eval_out: dict[str, Path] = {}
    report_out: dict[str, Path] = {}
    try:
        for dataset_group, dataset_root in dataset_specs.items():
            event_logs_dir, active_ts, exp_ids, max_run_index = _prepare_local_event_log_view(
                dataset_root=dataset_root,
                dataset_tag=dataset_group,
                execution_timestamp=output_timestamp,
                tmp_root=tmp_root,
                num_runs=num_runs,
            )
            core_tables = run_synthetic_assessment_core(
                project_root=project_root,
                results_root=results_root,
                event_logs_dir=event_logs_dir,
                active_timestamp=active_ts,
                ground_truth_id="ground_truth",
                experiment_ids=exp_ids,
                num_runs=num_runs,
                max_run_index=max_run_index,
                assessment_config=SyntheticEvaluationConfig(
                    catboost_iterations=int(catboost_iterations),
                    catboost_depth=int(catboost_depth),
                    random_seed=int(random_seed),
                    ctdd_bin_seconds=int(ctdd_bin_seconds),
                    ctdd_method=str(ctdd_method),
                ),
                internal_patterns_top_k=5,
            )
            eval_path, report_path = _write_domain_summaries(
                domain="real",
                dataset_group=dataset_group,
                core_tables=_normalize_real_core_tables(core_tables=core_tables),
                reports_dir=reports_dir,
                output_timestamp=output_timestamp,
                source_timestamp=output_timestamp,
                synthetic_input_dir=synthetic_input_dir,
                real_input_dir=real_input_dir,
            )
            eval_out[dataset_group] = eval_path
            report_out[dataset_group] = report_path
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return eval_out, report_out
