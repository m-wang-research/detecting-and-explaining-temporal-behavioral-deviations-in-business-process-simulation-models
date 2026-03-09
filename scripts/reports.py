from __future__ import annotations

"""Build figures and tables from report summaries."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

EXP_LABEL_MAP = {
    "BASELINE_0": r"$S_{\mathrm{BASE}}$",
    "A_MEAN_0p5": r"$S_{\mathrm{A1}}$",
    "A_MEAN_0p7": r"$S_{\mathrm{A2}}$",
    "A_MEAN_1p3": r"$S_{\mathrm{A3}}$",
    "A_MEAN_1p5": r"$S_{\mathrm{A4}}$",
    "A_SHAPE_gamma_k2": r"$S_{\mathrm{A5}}$",
    "P_MEAN_0p5": r"$S_{\mathrm{P1}}$",
    "P_MEAN_0p7": r"$S_{\mathrm{P2}}$",
    "P_MEAN_1p3": r"$S_{\mathrm{P3}}$",
    "P_MEAN_1p5": r"$S_{\mathrm{P4}}$",
    "P_SHAPE_logn": r"$S_{\mathrm{P5}}$",
    "R_CAP_1": r"$S_{\mathrm{R1}}$",
    "R_CAP_3": r"$S_{\mathrm{R2}}$",
    "AR_A1p5_R0p5": r"$S_{\mathrm{AR}}$",
    "AP_A1p5_P1p5": r"$S_{\mathrm{AP}}$",
}

PAPER_EXP_ORDER = [
    "A_MEAN_0p7",
    "A_MEAN_0p5",
    "AP_A1p5_P1p5",
    "AR_A1p5_R0p5",
    "BASELINE_0",
    "R_CAP_3",
    "R_CAP_1",
    "P_SHAPE_logn",
    "P_MEAN_1p5",
    "P_MEAN_1p3",
    "P_MEAN_0p7",
    "P_MEAN_0p5",
    "A_SHAPE_gamma_k2",
    "A_MEAN_1p5",
    "A_MEAN_1p3",
]

PAPER_LABEL_ORDER = [
    r"$S_{\mathrm{AP}}$",
    r"$S_{\mathrm{AR}}$",
    r"$S_{\mathrm{R2}}$",
    r"$S_{\mathrm{R1}}$",
    r"$S_{\mathrm{P5}}$",
    r"$S_{\mathrm{P4}}$",
    r"$S_{\mathrm{P3}}$",
    r"$S_{\mathrm{P2}}$",
    r"$S_{\mathrm{P1}}$",
    r"$S_{\mathrm{A5}}$",
    r"$S_{\mathrm{A4}}$",
    r"$S_{\mathrm{A3}}$",
    r"$S_{\mathrm{A2}}$",
    r"$S_{\mathrm{A1}}$",
    r"$S_{\mathrm{BASE}}$",
]

FIG4_LABEL_ORDER = [
    r"$S_{\mathrm{BASE}}$",
    r"$S_{\mathrm{A1}}$",
    r"$S_{\mathrm{A2}}$",
    r"$S_{\mathrm{A3}}$",
    r"$S_{\mathrm{A4}}$",
    r"$S_{\mathrm{A5}}$",
    r"$S_{\mathrm{P1}}$",
    r"$S_{\mathrm{P2}}$",
    r"$S_{\mathrm{P3}}$",
    r"$S_{\mathrm{P4}}$",
    r"$S_{\mathrm{P5}}$",
    r"$S_{\mathrm{R1}}$",
    r"$S_{\mathrm{R2}}$",
    r"$S_{\mathrm{AR}}$",
    r"$S_{\mathrm{AP}}$",
]

DEFAULT_FONT_CFG = {
    "panel_title": 15,
    "axis_label": 15,
    "tick_label": 14,
    "legend": 14,
    "legend_title": 14,
}

PAGE_WIDTH_INCH = 14.2
BLUE_DARK = "#4d94ff"
BLUE_LIGHT = "#b3d1ff"
RED_DARK = "#ff8533"
RED_LIGHT = "#ffd9b3"
GREEN_DARK = "#33cc80"
GREEN_LIGHT = "#b3ffd9"

ARRIVAL_SHADES = ["#e6f0ff", "#b3d1ff", "#80b3ff", "#4d94ff", "#1a75ff", "#003d99"]
PROCESSING_SHADES = ["#fff0e6", "#ffd9b3", "#ffb366", "#ff8533", "#cc5200", "#7a2e00"]
RESOURCE_SHADES = ["#e6fff2", "#b3ffd9", "#66ffb3", "#33cc80", "#1a7a4d", "#004d26"]


@dataclass(frozen=True)
class ReportConfig:
    dpi: int = 300


# ---------------------------------------------------------------------------
# Shared report helpers
# ---------------------------------------------------------------------------

def _get_experiment_label(exp_name: str) -> str:
    exp_name = str(exp_name)
    return EXP_LABEL_MAP.get(exp_name, exp_name)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _format_mean_std(mean_value: float, std_value: float, decimals: int = 1) -> str:
    mean_num = pd.to_numeric(mean_value, errors="coerce")
    std_num = pd.to_numeric(std_value, errors="coerce")
    if pd.isna(mean_num):
        return ""
    if pd.isna(std_num) or abs(float(std_num)) < 1e-12:
        return f"{float(mean_num):.{decimals}f}"
    return f"{float(mean_num):.{decimals}f} ± {float(std_num):.{decimals}f}"


def _event_log_time_span_days(df: pd.DataFrame) -> float:
    ts_cols: list[pd.Series] = []
    for col in ["start_time", "completion_time", "end_time"]:
        if col in df.columns:
            values = pd.to_datetime(df[col], errors="coerce")
            if values.notna().any():
                ts_cols.append(values)
    if not ts_cols:
        return float("nan")
    min_ts = min(series.min() for series in ts_cols)
    max_ts = max(series.max() for series in ts_cols)
    return float((max_ts - min_ts).total_seconds() / 86400.0)


def _summarize_event_log_paths(csv_paths: list[Path]) -> dict[str, float]:
    case_counts: list[float] = []
    spans: list[float] = []
    for csv_path in csv_paths:
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if "case_id" not in df.columns:
            continue
        case_counts.append(float(pd.Series(df["case_id"]).nunique()))
        spans.append(_event_log_time_span_days(df))
    if not case_counts:
        return {
            "simulation_runs": 0,
            "case_mean": float("nan"),
            "case_std": float("nan"),
            "time_span_days": float("nan"),
        }
    case_series = pd.Series(case_counts, dtype=float)
    span_series = pd.Series(spans, dtype=float)
    return {
        "simulation_runs": int(len(case_counts)),
        "case_mean": float(case_series.mean()),
        "case_std": float(case_series.std(ddof=1)) if len(case_counts) > 1 else 0.0,
        "time_span_days": float(span_series.mean()),
    }


def _read_report_sheet(summary_xlsx: Path, sheet_name: str) -> pd.DataFrame:
    xls = pd.ExcelFile(summary_xlsx)
    if sheet_name not in xls.sheet_names:
        raise ValueError(f"Missing required report sheet '{sheet_name}' in {summary_xlsx}")
    return pd.read_excel(xls, sheet_name=sheet_name)


def _validate_report_detection(df: pd.DataFrame) -> pd.DataFrame:
    need = {"experiment_id", "setting_code", "run_idx", "metric_name", "metric_value"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"Detection_Metrics missing columns: {sorted(need - set(df.columns))}")
    out = df.copy()
    out["metric_value"] = pd.to_numeric(out["metric_value"], errors="coerce")
    out["run_idx"] = pd.to_numeric(out["run_idx"], errors="coerce").astype("Int64")
    return out


def _validate_report_cycle(df: pd.DataFrame) -> pd.DataFrame:
    need = {"experiment_id", "setting_code", "y_pred", "stat_name", "stat_value"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"Cycle_Time_By_Label missing columns: {sorted(need - set(df.columns))}")
    out = df.copy()
    out["y_pred"] = pd.to_numeric(out["y_pred"], errors="coerce").astype("Int64")
    out["stat_value"] = pd.to_numeric(out["stat_value"], errors="coerce")
    return out


def _validate_report_attr(df: pd.DataFrame) -> pd.DataFrame:
    need = {"experiment_id", "run_idx", "aspect", "rank_value", "is_manipulated"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"Aspect_Attribution missing columns: {sorted(need - set(df.columns))}")
    out = df.copy()
    out["run_idx"] = pd.to_numeric(out["run_idx"], errors="coerce").astype("Int64")
    out["rank_value"] = pd.to_numeric(out["rank_value"], errors="coerce")
    out["is_manipulated"] = pd.to_numeric(out["is_manipulated"], errors="coerce")
    return out


def _validate_report_patterns(df: pd.DataFrame) -> pd.DataFrame:
    need = {"experiment_id", "aspect", "feature_name", "share", "direction", "rank"}
    if not need.issubset(set(df.columns)):
        raise ValueError(
            f"Intra_Aspect_Patterns missing columns: {sorted(need - set(df.columns))}"
        )
    out = df.copy()
    out["share"] = pd.to_numeric(out["share"], errors="coerce")
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce")
    return out


def _dir_to_hatch_pms(direction_value: object) -> str:
    if direction_value is None or (
        isinstance(direction_value, float) and np.isnan(direction_value)
    ):
        return ""
    try:
        d = float(direction_value)
    except Exception:
        s = str(direction_value).lower()
        if s == "pos":
            return "++"
        if s == "neg":
            return "--"
        return ""
    if abs(d) < 1e-12:
        return ""
    return "++" if d > 0 else "--"


def _dir_to_legend_key(direction_value: object) -> str | None:
    if direction_value is None:
        return None
    if isinstance(direction_value, float) and np.isnan(direction_value):
        return None
    try:
        d = float(direction_value)
        if abs(d) < 1e-12:
            return "none"
        return "pos" if d > 0 else "neg"
    except Exception:
        s = str(direction_value).strip().lower()
        if s in {"", "nan", "na", "null"}:
            return None
        if s in {"pos", "positive", "+"}:
            return "pos"
        if s in {"neg", "negative", "-"}:
            return "neg"
        if s in {"none", "neutral", "no_direction", "no direction", "zero", "0"}:
            return "none"
        return None


def _feature_group(feature_name: str) -> str:
    s = str(feature_name).strip().lower()
    if s == "resource_count":
        return "resource"
    if re.match(r"^a[_\-]", s) or "arrival" in s or "inter_arrival" in s:
        return "arrival"
    if re.match(r"^r[_\-]", s) or "resource" in s:
        return "resource"
    if (
        re.match(r"^p[_\-]", s)
        or s.startswith("proc_")
        or s.startswith("inter_arrival_time_shape_")
        or s.startswith("inter_arrival_time_scale_")
        or "_shape_" in s
        or "_scale_" in s
        or "process" in s
        or "waiting" in s
    ):
        return "processing"
    return "other"


def _build_feature_color_map(
    feature_names: list[str], weights: dict[str, float]
) -> dict[str, str]:
    from matplotlib import colors as mcolors

    by_group: dict[str, list[str]] = {
        "arrival": [],
        "processing": [],
        "resource": [],
        "other": [],
    }
    for f in feature_names:
        by_group[_feature_group(f)].append(f)

    out: dict[str, str] = {}

    def _tint(hex_color: str, factor: float) -> str:
        rgb = np.array(mcolors.to_rgb(hex_color), dtype=float)
        if factor >= 1.0:
            rgb = rgb + (1.0 - rgb) * (factor - 1.0)
        else:
            rgb = rgb * factor
        rgb = np.clip(rgb, 0.0, 1.0)
        return mcolors.to_hex(rgb)

    def _expand_shades(shades: list[str], n: int) -> list[str]:
        if n <= len(shades):
            return shades[:n]
        out_colors: list[str] = []
        cycle = 0
        while len(out_colors) < n:
            if cycle == 0:
                factor = 1.0
            else:
                step = 0.14 * ((cycle + 1) // 2)
                factor = 1.0 + step if cycle % 2 == 1 else 1.0 - step
                factor = min(1.45, max(0.50, factor))
            for c in shades:
                if len(out_colors) >= n:
                    break
                out_colors.append(_tint(c, factor))
            cycle += 1
        return out_colors[:n]

    for group, shades in [
        ("arrival", ARRIVAL_SHADES),
        ("processing", PROCESSING_SHADES),
        ("resource", RESOURCE_SHADES),
    ]:
        feats = by_group[group]
        feats = sorted(feats, key=lambda x: weights.get(x, 0.0), reverse=True)
        assigned = _expand_shades(shades, len(feats))
        for i, f in enumerate(feats):
            out[f] = assigned[i]

    other = sorted(by_group["other"], key=lambda x: weights.get(x, 0.0), reverse=True)
    if other:
        neutral = _expand_shades(
            ["#e0e0e0", "#cfcfcf", "#bdbdbd", "#a8a8a8"], len(other)
        )
        for i, f in enumerate(other):
            out[f] = neutral[i]

    seen: set[str] = set()
    for feat in list(out.keys()):
        c = out[feat]
        if c not in seen:
            seen.add(c)
            continue
        rgb = list(mcolors.to_rgb(c))
        for _ in range(20):
            rgb = [max(0.0, v * 0.94) for v in rgb]
            cc = mcolors.to_hex(rgb)
            if cc not in seen:
                out[feat] = cc
                seen.add(cc)
                break
    return out


def _limit_top_features_with_others(df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    if df.empty:
        return df
    needed = {"experiment_id", "aspect", "feature_name", "share", "rank"}
    if not needed.issubset(set(df.columns)):
        return df

    rows: list[dict] = []
    for (exp, asp), g in df.groupby(["experiment_id", "aspect"], dropna=False):
        sub = g.copy()
        sub["share"] = pd.to_numeric(sub["share"], errors="coerce").fillna(0.0)
        sub["rank"] = (
            pd.to_numeric(sub["rank"], errors="coerce").fillna(999).astype(int)
        )

        others_share = float(sub[sub["feature_name"] == "Others"]["share"].sum())
        non_others = sub[sub["feature_name"] != "Others"].sort_values("rank")
        keep = non_others.head(int(max(1, top_k))).copy()

        keep_feats = set(keep["feature_name"].astype(str).tolist())
        overflow_share = float(
            non_others[~non_others["feature_name"].astype(str).isin(keep_feats)][
                "share"
            ].sum()
        )

        for _, r in keep.iterrows():
            rows.append(
                {
                    "experiment_id": exp,
                    "aspect": asp,
                    "feature_name": r["feature_name"],
                    "share": float(r["share"]),
                    "rank": int(r["rank"]),
                    "direction": r.get("direction", np.nan),
                }
            )

        rem = others_share + overflow_share
        if rem > 0:
            rows.append(
                {
                    "experiment_id": exp,
                    "aspect": asp,
                    "feature_name": "Others",
                    "share": float(rem),
                    "rank": 999,
                    "direction": np.nan,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return df
    return out


class ReportBuilder:
    def __init__(self, config: ReportConfig):
        self.config = config

    def build(
        self,
        *,
        summary_xlsx: Path | None,
        figures_dir: Path,
        real_summary_files: list[Path] | None = None,
    ) -> Path:
        figures_dir.mkdir(parents=True, exist_ok=True)

        det_df = pd.DataFrame()
        cyc_df = pd.DataFrame()
        attr_df = pd.DataFrame()
        patterns_df = pd.DataFrame()
        if summary_xlsx is not None:
            det_df = _validate_report_detection(_read_report_sheet(summary_xlsx, "Detection_Metrics"))
            cyc_df = _validate_report_cycle(_read_report_sheet(summary_xlsx, "Cycle_Time_By_Label"))
            attr_df = _validate_report_attr(_read_report_sheet(summary_xlsx, "Aspect_Attribution"))
            patterns_df = _validate_report_patterns(
                _read_report_sheet(summary_xlsx, "Intra_Aspect_Patterns")
            )
        fig57 = pd.DataFrame()
        real_fig7_long = pd.DataFrame()
        if real_summary_files:
            parts: list[pd.DataFrame] = []
            for p in real_summary_files:
                if Path(p).exists():
                    df_part = _validate_report_patterns(
                        _read_report_sheet(Path(p), "Intra_Aspect_Patterns")
                    )
                    if not df_part.empty:
                        parts.append(df_part)
            if parts:
                real_fig7_long = pd.concat(parts, ignore_index=True)

        synth_ds_df = pd.DataFrame()
        if not det_df.empty:
            self._plot_synthetic_detection_performance(det_df, figures_dir)
            synth_ds_df = self._build_synthetic_deviation_score_df(det_df)
            if not synth_ds_df.empty:
                self._write_synthetic_deviation_score_table(det_df, figures_dir)
            self._write_synthetic_event_log_statistics_table(det_df, figures_dir)

        if not cyc_df.empty:
            self._plot_synthetic_cycle_time_profiles(cyc_df, figures_dir)

        synth_attr_df = pd.DataFrame()
        if not attr_df.empty:
            synth_attr_df = self._build_synthetic_aspect_ranking_df(attr_df)

        real_b12 = None
        real_b17 = None
        if real_summary_files:
            real_b12 = next(
                (
                    Path(p)
                    for p in real_summary_files
                    if "bpic12" in Path(p).name.lower()
                ),
                None,
            )
            real_b17 = next(
                (
                    Path(p)
                    for p in real_summary_files
                    if "bpic17" in Path(p).name.lower()
                ),
                None,
            )

        if real_b12 is not None and real_b17 is not None:
            self._plot_real_detection_performance(
                real_bpic12_report=real_b12,
                real_bpic17_report=real_b17,
                out_dir=figures_dir,
            )
            self._plot_real_aspect_contribution_rankings(
                real_bpic12_report=real_b12,
                real_bpic17_report=real_b17,
                out_dir=figures_dir,
            )
            real_cycle_df = self._build_real_cycle_time_profiles(
                real_bpic12_report=real_b12,
                real_bpic17_report=real_b17,
            )
            if not real_cycle_df.empty:
                self._plot_real_cycle_time_profiles(real_cycle_df, figures_dir)
                self._write_real_deviation_score_table(
                real_bpic12_report=real_b12,
                real_bpic17_report=real_b17,
                out_dir=figures_dir,
            )
                self._write_real_event_log_statistics_tables(out_dir=figures_dir)

            if not synth_ds_df.empty and not synth_attr_df.empty:
                self._plot_combined_ds_attr(
                    ds_df=synth_ds_df,
                    attr_df=synth_attr_df,
                    out_path=figures_dir / "Synthetic_Attribution_Combined.png",
                    out_path_bottom_only=figures_dir / "Synthetic_Contribution_Rankings.png",
                    title_top="Synthetic Deviation Scores by Configuration",
                    title_bottom="Synthetic Contribution Rankings from Attribution by Configuration",
                    show_dataset_legend=False,
                )
        if (summary_xlsx is not None and not patterns_df.empty) or (not real_fig7_long.empty):
            self._plot_internal_pattern_figures(
                fig57,
                figures_dir,
                real_fig7_long=real_fig7_long,
                fig5_long=patterns_df,
            )

        return summary_xlsx if summary_xlsx is not None else figures_dir

    # ------------------------------------------------------------------
    # Summary tables
    # ------------------------------------------------------------------

    def _build_synthetic_deviation_score_df(self, detection_df: pd.DataFrame) -> pd.DataFrame:
        need = {"experiment_id", "metric_name", "metric_value"}
        if detection_df.empty or not need.issubset(set(detection_df.columns)):
            return pd.DataFrame()
        ds_rows = detection_df[detection_df["metric_name"].astype(str) == "DS"].copy()
        detection_summary = (
            ds_rows.groupby("experiment_id", as_index=False)["metric_value"]
            .agg(["mean", "std"])
            .reset_index()
            .rename(columns={"mean": "DS", "std": "DS_std"})
        )
        detection_summary["setting_code"] = detection_summary["experiment_id"].astype(str).map(_get_experiment_label)
        label_order_map = {lab: i for i, lab in enumerate(FIG4_LABEL_ORDER, start=1)}
        detection_summary["plot_order"] = (
            detection_summary["setting_code"].astype(str).map(label_order_map).fillna(999).astype(int)
        )
        detection_summary["dataset"] = "Synthetic"
        return detection_summary.sort_values(["plot_order", "setting_code"]).reset_index(drop=True)

    def _write_synthetic_deviation_score_table(self, detection_df: pd.DataFrame, out_dir: Path) -> None:
        need = {"experiment_id", "run_idx", "metric_name", "metric_value"}
        if detection_df.empty or not need.issubset(set(detection_df.columns)):
            return
        ds_rows = detection_df[detection_df["metric_name"].astype(str) == "DS"].copy()
        summary_table = (
            ds_rows.groupby("experiment_id", as_index=False)
            .agg(
                simulation_runs=("run_idx", "nunique"),
                ds_mean=("metric_value", "mean"),
                ds_std=("metric_value", "std"),
            )
        )
        summary_table["setting_code"] = summary_table["experiment_id"].astype(str).map(_get_experiment_label)
        label_order_map = {lab: i for i, lab in enumerate(FIG4_LABEL_ORDER, start=1)}
        summary_table["plot_order"] = (
            summary_table["setting_code"].astype(str).map(label_order_map).fillna(999).astype(int)
        )
        summary_table["Deviation score"] = summary_table.apply(
            lambda row: _format_mean_std(row["ds_mean"], row["ds_std"], decimals=3),
            axis=1,
        )
        output_table = (
            summary_table.sort_values(["plot_order", "setting_code"])[["setting_code", "simulation_runs", "Deviation score"]]
            .rename(columns={"setting_code": "Configuration", "simulation_runs": "Simulation runs"})
        )
        output_table.to_excel(
            out_dir / "Synthetic_Deviation_Scores_By_Configuration.xlsx",
            index=False,
        )

    def _write_synthetic_event_log_statistics_table(self, run_details_df: pd.DataFrame, out_dir: Path) -> None:
        need = {"timestamp", "experiment_id"}
        if run_details_df.empty or not need.issubset(set(run_details_df.columns)):
            return
        timestamps = run_details_df["timestamp"].dropna().astype(str)
        if timestamps.empty:
            return
        active_timestamp = timestamps.mode().iloc[0]
        data_root = (
            _project_root()
            / "data"
            / "synthetic"
            / "time"
            / "travel_agency"
            / "travel_agency_simpn"
            / active_timestamp
        )
        if not data_root.exists():
            return
        rows: list[dict[str, object]] = []
        folder_order = [("ground_truth", r"$S_{\mathrm{GT}}$")] + [
            (experiment_id, _get_experiment_label(experiment_id)) for experiment_id in EXP_LABEL_MAP
        ]
        for folder_name, label in folder_order:
            csv_paths = sorted((data_root / folder_name).glob("*.csv"))
            if not csv_paths:
                continue
            stats = _summarize_event_log_paths(csv_paths)
            rows.append(
                {
                    "Dataset": label,
                    "Simulation runs": stats["simulation_runs"],
                    "Time span (days)": round(float(stats["time_span_days"]), 1),
                }
            )
        if not rows:
            return
        pd.DataFrame(rows).to_excel(
            out_dir / "Synthetic_Simulated_Event_Log_Statistics.xlsx",
            index=False,
        )

    def _write_real_deviation_score_table(
        self,
        *,
        real_bpic12_report: Path,
        real_bpic17_report: Path,
        out_dir: Path,
    ) -> None:
        bpic12_detection_df = self._load_real_detection_metrics(real_bpic12_report)
        bpic17_detection_df = self._load_real_detection_metrics(real_bpic17_report)
        detection_df = pd.concat([bpic12_detection_df, bpic17_detection_df], ignore_index=True)
        need = {"experiment_id", "run_idx", "metric_name", "metric_value"}
        if detection_df.empty or not need.issubset(set(detection_df.columns)):
            return
        ds_rows = detection_df[detection_df["metric_name"].astype(str) == "DS"].copy()
        ds_rows["setting_code"] = ds_rows["experiment_id"].astype(str)
        summary_table = (
            ds_rows.groupby("setting_code", as_index=False)
            .agg(
                simulation_runs=("run_idx", "nunique"),
                ds_mean=("metric_value", "mean"),
                ds_std=("metric_value", "std"),
            )
        )
        order_map = {
            "BPIC12_SIMOD": 1,
            "BPIC12_ServiceMiner": 2,
            "BPIC17_SIMOD": 3,
            "BPIC17_ServiceMiner": 4,
        }
        summary_table["plot_order"] = summary_table["setting_code"].map(order_map).fillna(999).astype(int)
        summary_table["Deviation score"] = summary_table.apply(
            lambda row: _format_mean_std(row["ds_mean"], row["ds_std"], decimals=3),
            axis=1,
        )
        output_table = (
            summary_table.sort_values(["plot_order", "setting_code"])[["setting_code", "simulation_runs", "Deviation score"]]
            .rename(columns={"setting_code": "Configuration", "simulation_runs": "Simulation runs"})
        )
        output_table.to_excel(
            out_dir / "Real_Deviation_Scores_By_Dataset_and_Simulation_Tool.xlsx",
            index=False,
        )

    def _write_real_event_log_statistics_tables(self, *, out_dir: Path) -> None:
        data_root = _project_root() / "data" / "real" / "time"
        source_specs = [
            ("BPIC12", data_root / "bpic_2012" / "BPIC_2012_test.csv"),
            ("BPIC17", data_root / "bpic_2017" / "BPIC_2017_test.csv"),
        ]
        source_rows: list[dict[str, object]] = []
        for label, csv_path in source_specs:
            stats = _summarize_event_log_paths([csv_path])
            if not stats["simulation_runs"]:
                continue
            source_rows.append(
                {
                    "Dataset": label,
                    "Time span (days)": round(float(stats["time_span_days"]), 1),
                }
            )
        if source_rows:
            pd.DataFrame(source_rows).to_excel(
                out_dir / "Real_Source_Event_Log_Statistics.xlsx",
                index=False,
            )

        sim_specs = [
            ("BPIC12_SIMOD", data_root / "bpic_2012" / "bpic_2012_SIMOD"),
            ("BPIC12_ServiceMiner", data_root / "bpic_2012" / "bpic_2012_ServiceMiner"),
            ("BPIC17_SIMOD", data_root / "bpic_2017" / "bpic_2017_SIMOD"),
            ("BPIC17_ServiceMiner", data_root / "bpic_2017" / "bpic_2017_ServiceMiner"),
        ]
        sim_rows: list[dict[str, object]] = []
        for label, folder in sim_specs:
            stats = _summarize_event_log_paths(sorted(folder.glob("*.csv")))
            if not stats["simulation_runs"]:
                continue
            sim_rows.append(
                {
                    "Dataset": label,
                    "Simulation runs": stats["simulation_runs"],
                    "Time span (days)": round(float(stats["time_span_days"]), 1),
                }
            )
        if sim_rows:
            pd.DataFrame(sim_rows).to_excel(
                out_dir / "Real_Simulated_Event_Log_Statistics.xlsx",
                index=False,
            )

    # ------------------------------------------------------------------
    # Synthetic attribution figures
    # ------------------------------------------------------------------

    def _build_synthetic_aspect_ranking_df(self, attribution_df: pd.DataFrame) -> pd.DataFrame:
        need = {"experiment_id", "aspect", "rank_value"}
        if attribution_df.empty or not need.issubset(set(attribution_df.columns)):
            return pd.DataFrame()
        rows = []
        def _changed_flags(exp_id: str) -> tuple[bool, bool, bool]:
            experiment_name = str(exp_id)
            ca = experiment_name.startswith("A_") or experiment_name in {"AR_A1p5_R0p5", "AP_A1p5_P1p5"}
            cp = experiment_name.startswith("P_") or experiment_name == "AP_A1p5_P1p5"
            cr = experiment_name.startswith("R_") or experiment_name == "AR_A1p5_R0p5"
            return ca, cp, cr
        for exp_id, experiment_rows in attribution_df.groupby("experiment_id"):
            ca, cp, cr = _changed_flags(str(exp_id))
            arrival_ranks = pd.to_numeric(experiment_rows.loc[experiment_rows["aspect"].astype(str) == "arrival", "rank_value"], errors="coerce").dropna()
            processing_ranks = pd.to_numeric(experiment_rows.loc[experiment_rows["aspect"].astype(str) == "processing", "rank_value"], errors="coerce").dropna()
            resource_ranks = pd.to_numeric(experiment_rows.loc[experiment_rows["aspect"].astype(str) == "resource", "rank_value"], errors="coerce").dropna()
            rows.append(
                {
                    "setting_code": _get_experiment_label(str(exp_id)),
                    "experiment_id": str(exp_id),
                    "mean_arrival": float(arrival_ranks.mean()) if not arrival_ranks.empty else float("nan"),
                    "std_arrival": float(arrival_ranks.std(ddof=1)) if len(arrival_ranks) > 1 else 0.0,
                    "mean_processing": float(processing_ranks.mean()) if not processing_ranks.empty else float("nan"),
                    "std_processing": float(processing_ranks.std(ddof=1)) if len(processing_ranks) > 1 else 0.0,
                    "mean_resource": float(resource_ranks.mean()) if not resource_ranks.empty else float("nan"),
                    "std_resource": float(resource_ranks.std(ddof=1)) if len(resource_ranks) > 1 else 0.0,
                    "changed_arrival": bool(ca),
                    "changed_processing": bool(cp),
                    "changed_resource": bool(cr),
                    "dataset": "Synthetic",
                }
            )
        aspect_ranking_df = pd.DataFrame(rows)
        if aspect_ranking_df.empty:
            return aspect_ranking_df
        label_order_map = {lab: i for i, lab in enumerate(FIG4_LABEL_ORDER, start=1)}
        aspect_ranking_df["plot_order"] = (
            aspect_ranking_df["setting_code"].astype(str).map(label_order_map).fillna(999).astype(int)
        )
        return aspect_ranking_df.sort_values(["plot_order", "setting_code"]).reset_index(drop=True)

    def _plot_combined_ds_attr(
        self,
        *,
        ds_df: pd.DataFrame,
        attr_df: pd.DataFrame,
        out_path: Path,
        out_path_bottom_only: Path | None,
        title_top: str,
        title_bottom: str,
        show_dataset_legend: bool,
    ) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        if ds_df.empty or attr_df.empty:
            return
        fig = plt.figure(figsize=(PAGE_WIDTH_INCH, 6.0))
        outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 2.4], hspace=0.32)
        ax_top = fig.add_subplot(outer[0, 0])
        lower = outer[1, 0].subgridspec(
            3, 2, width_ratios=[1.0, 0.24], hspace=0.10, wspace=0.05
        )
        ax_a = fig.add_subplot(lower[0, 0])
        ax_p = fig.add_subplot(lower[1, 0], sharex=ax_a)
        ax_r = fig.add_subplot(lower[2, 0], sharex=ax_a)
        ax_leg = fig.add_subplot(lower[1, 1])
        ax_leg.axis("off")

        ds = ds_df.copy()
        if "plot_order" in ds.columns:
            ds = ds.sort_values(["plot_order", "setting_code"])
        else:
            ds = ds.sort_values("setting_code")
        labels = ds["setting_code"].astype(str).tolist()
        x = np.arange(len(labels), dtype=float)
        vals = pd.to_numeric(ds["DS"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        ax_top.bar(
            x,
            vals,
            color=BLUE_DARK,
            edgecolor="#333333",
            linewidth=0.8,
        )
        ax_top.axhline(0.0, color="#555555", linestyle="--", linewidth=1.4, alpha=0.9)
        ax_top.set_ylabel("Deviation Score", fontsize=15)
        ax_top.set_title("(a) Synthetic Deviation Scores by Configuration (n=10 Runs)", fontsize=15, pad=8)
        ax_top.set_ylim(0.0, 1.02)
        ax_top.grid(axis="y", alpha=0.35, linewidth=0.6)
        ax_top.tick_params(axis="y", labelsize=14)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels(labels, rotation=50, ha="right", fontsize=14)

        adf = attr_df.copy()
        if "plot_order" in adf.columns:
            adf = adf.sort_values(["plot_order", "setting_code"])
        else:
            adf = adf.sort_values("setting_code")
        labels2 = adf["setting_code"].astype(str).tolist()
        x2 = np.arange(len(labels2), dtype=float)
        aspect_specs = [
            ("Arrival", "mean_arrival", "std_arrival", "changed_arrival", BLUE_LIGHT, BLUE_DARK),
            ("Processing", "mean_processing", "std_processing", "changed_processing", RED_LIGHT, RED_DARK),
            ("Resource", "mean_resource", "std_resource", "changed_resource", GREEN_LIGHT, GREEN_DARK),
        ]
        for i, (ax_i, (asp, col, std_col, changed_col, c_light, c_dark)) in enumerate(
            zip([ax_a, ax_p, ax_r], aspect_specs)
        ):
            vv = pd.to_numeric(adf[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ee = pd.to_numeric(adf.get(std_col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if changed_col in adf.columns:
                flags = adf[changed_col].fillna(False).astype(bool).to_numpy()
                colors = np.where(flags, c_light, c_light)
            else:
                colors = [c_light] * len(vv)
            bars = ax_i.bar(
                x2,
                vv,
                yerr=ee,
                color=colors,
                edgecolor="#333333",
                linewidth=0.7,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333", "capsize": 1.5},
            )
            if changed_col in adf.columns:
                for b, is_changed in zip(bars, flags.tolist()):
                    b.set_hatch("///" if is_changed else "")
            ax_i.set_ylabel(asp, fontsize=15)
            ax_i.grid(axis="y", alpha=0.35, linewidth=0.6)
            ax_i.tick_params(axis="y", labelsize=14)
            if i < 2:
                ax_i.tick_params(axis="x", labelbottom=False)
            else:
                ax_i.set_xticks(x2)
                ax_i.set_xticklabels(labels2, rotation=50, ha="right", fontsize=14)

        ax_a.set_title(
            "(b) Synthetic Contribution Rankings from Attribution by Configuration (n=10 Runs)",
            fontsize=15,
            pad=6,
        )

        legend_handles = [
            Patch(facecolor="#e6e6e6", edgecolor="#333333", hatch="///", label="Manipulated"),
            Patch(facecolor="#e6e6e6", edgecolor="#333333", hatch="", label="Not manipulated"),
        ]
        ax_leg.legend(
            handles=legend_handles,
            title="Setting status by aspect",
            loc="center",
            fontsize=14,
            title_fontsize=14,
            frameon=True,
        )

        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
        plt.savefig(out_path, dpi=self.config.dpi, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

        if out_path_bottom_only is not None:
            fig_b = plt.figure(figsize=(PAGE_WIDTH_INCH, 4.6))
            lower_b = fig_b.add_gridspec(3, 2, width_ratios=[1.0, 0.24], hspace=0.10, wspace=0.05)
            ax_b_a = fig_b.add_subplot(lower_b[0, 0])
            ax_b_p = fig_b.add_subplot(lower_b[1, 0], sharex=ax_b_a)
            ax_b_r = fig_b.add_subplot(lower_b[2, 0], sharex=ax_b_a)
            ax_b_leg = fig_b.add_subplot(lower_b[1, 1])
            ax_b_leg.axis("off")

            for i, (ax_i, (asp, col, std_col, changed_col, c_light, _)) in enumerate(
                zip([ax_b_a, ax_b_p, ax_b_r], aspect_specs)
            ):
                vv = pd.to_numeric(adf[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                ee = pd.to_numeric(adf.get(std_col, 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if changed_col in adf.columns:
                    flags = adf[changed_col].fillna(False).astype(bool).to_numpy()
                    colors = np.where(flags, c_light, c_light)
                else:
                    flags = np.zeros(len(vv), dtype=bool)
                    colors = [c_light] * len(vv)
                bars = ax_i.bar(
                    x2,
                    vv,
                    yerr=ee,
                    color=colors,
                    edgecolor="#333333",
                    linewidth=0.7,
                    error_kw={"elinewidth": 0.8, "ecolor": "#333333", "capsize": 1.5},
                )
                for b, is_changed in zip(bars, flags.tolist()):
                    b.set_hatch("///" if is_changed else "")
                ax_i.set_ylabel(asp, fontsize=15)
                ax_i.grid(axis="y", alpha=0.35, linewidth=0.6)
                ax_i.tick_params(axis="y", labelsize=14)
                if i < 2:
                    ax_i.tick_params(axis="x", labelbottom=False)
                else:
                    ax_i.set_xticks(x2)
                    ax_i.set_xticklabels(labels2, rotation=50, ha="right", fontsize=14)

            ax_b_leg.legend(
                handles=legend_handles,
                title="Setting status by aspect",
                loc="center",
                fontsize=14,
                title_fontsize=14,
                frameon=True,
            )
            fig_b.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.12)
            plt.savefig(out_path_bottom_only, dpi=self.config.dpi, bbox_inches="tight", pad_inches=0.02)
            plt.close(fig_b)

    # ------------------------------------------------------------------
    # Detection and cycle-time figures
    # ------------------------------------------------------------------

    def _plot_synthetic_detection_performance(self, det_df: pd.DataFrame, out_dir: Path) -> None:
        import matplotlib.pyplot as plt

        needed = {"experiment_id", "metric_name", "metric_value"}
        if det_df.empty or not needed.issubset(set(det_df.columns)):
            return
        detection_summary = (
            det_df.groupby(["experiment_id", "metric_name"], as_index=False)["metric_value"]
            .agg(["mean", "std"])
            .reset_index()
            .pivot(index="experiment_id", columns="metric_name", values=["mean", "std"])
        )
        if detection_summary.empty:
            return
        detection_summary.columns = [f"{metric}_{stat}" for stat, metric in detection_summary.columns]
        detection_summary = detection_summary.reset_index()
        detection_summary["label"] = detection_summary["experiment_id"].astype(str).map(_get_experiment_label)
        present = set(detection_summary["label"].tolist())
        order = [x for x in PAPER_LABEL_ORDER if x in present]
        for x in detection_summary["label"].tolist():
            if x not in order:
                order.append(x)
        detection_summary["label_cat"] = pd.Categorical(detection_summary["label"], categories=order, ordered=True)
        detection_summary = detection_summary.sort_values("label_cat", ascending=False).reset_index(drop=True)

        y = np.arange(len(detection_summary))
        is_base = detection_summary["label"].astype(str).str.contains("BASE", case=False, regex=False)
        fig, axes = plt.subplots(1, 5, figsize=(PAGE_WIDTH_INCH, 3.4), sharey=True)
        titles = ["(a) DS", "(b) CADD", "(c) CTDD", "(d) AEDD", "(e) CEDD"]
        for axis, metric_name, title in zip(axes, ["DS", "CADD", "CTDD", "AEDD", "CEDD"], titles):
            mean_values = pd.to_numeric(detection_summary.get(f"{metric_name}_mean"), errors="coerce").fillna(0.0).values
            std_values = pd.to_numeric(detection_summary.get(f"{metric_name}_std"), errors="coerce").fillna(0.0).values
            if metric_name == "DS":
                colors = [BLUE_LIGHT] * len(mean_values)
                for idx, is_baseline in enumerate(is_base.values):
                    if is_baseline:
                        colors[idx] = BLUE_DARK
            else:
                colors = [RED_LIGHT] * len(mean_values)
                for idx, is_baseline in enumerate(is_base.values):
                    if is_baseline:
                        colors[idx] = RED_DARK
            axis.barh(
                y,
                mean_values,
                xerr=std_values,
                color=colors,
                edgecolor="#333333",
                linewidth=0.4,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333", "capsize": 1.5},
            )
            if metric_name == "DS":
                axis.axvline(
                    0.0, color="#444444", linestyle="--", linewidth=1.0, alpha=0.8
                )
            axis.set_title(title, fontsize=15)
            axis.tick_params(axis="x", labelsize=14)
            axis.set_yticks(y)
            axis.set_yticklabels(detection_summary["label"].tolist(), fontsize=14)
            axis.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
        fig.subplots_adjust(left=0.20, right=0.99, wspace=0.18)
        plt.savefig(
            out_dir / "Synthetic_Detection_Performance.png",
            dpi=self.config.dpi,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

    def _load_real_detection_metrics(self, real_summary_xlsx: Path) -> pd.DataFrame:
        p = Path(real_summary_xlsx)
        if not p.exists():
            raise FileNotFoundError(f"Real summary not found: {real_summary_xlsx}")
        return _validate_report_detection(_read_report_sheet(p, "Detection_Metrics"))

    def _plot_real_detection_performance(
        self,
        *,
        real_bpic12_report: Path,
        real_bpic17_report: Path,
        out_dir: Path,
    ) -> None:
        import matplotlib.pyplot as plt

        d12 = self._load_real_detection_metrics(real_bpic12_report)
        d17 = self._load_real_detection_metrics(real_bpic17_report)
        det_df = pd.concat([d12, d17], ignore_index=True)
        needed = {"experiment_id", "metric_name", "metric_value"}
        if det_df.empty or not needed.issubset(set(det_df.columns)):
            return
        g = (
            det_df.groupby(["experiment_id", "metric_name"], as_index=False)["metric_value"]
            .agg(["mean", "std"])
            .reset_index()
            .pivot(index="experiment_id", columns="metric_name", values=["mean", "std"])
        )
        if g.empty:
            return
        g.columns = [f"{metric}_{stat}" for stat, metric in g.columns]
        g = g.reset_index()

        exp_order = [
            "BPIC12_SIMOD",
            "BPIC12_ServiceMiner",
            "BPIC17_SIMOD",
            "BPIC17_ServiceMiner",
        ]
        present = g["experiment_id"].astype(str).tolist()
        order = [x for x in exp_order if x in present] + [x for x in present if x not in exp_order]
        g["label"] = g["experiment_id"].astype(str).str.replace("_", "-", regex=False)
        g["order"] = g["experiment_id"].astype(str).map({k: i for i, k in enumerate(order)}).fillna(999).astype(int)
        g = g.sort_values("order", ascending=False).reset_index(drop=True)

        y = np.arange(len(g))
        fig, axes = plt.subplots(1, 5, figsize=(PAGE_WIDTH_INCH, 2.9), sharey=True)
        titles = ["(a) DS", "(b) CADD", "(c) CTDD", "(d) AEDD", "(e) CEDD"]
        for ax, mname, title in zip(axes, ["DS", "CADD", "CTDD", "AEDD", "CEDD"], titles):
            vals = pd.to_numeric(g.get(f"{mname}_mean"), errors="coerce").fillna(0.0).values
            errs = pd.to_numeric(g.get(f"{mname}_std"), errors="coerce").fillna(0.0).values
            if mname == "DS":
                colors = [BLUE_LIGHT if "2012" in str(e) else BLUE_DARK for e in g["experiment_id"]]
            else:
                colors = [RED_LIGHT if "2012" in str(e) else RED_DARK for e in g["experiment_id"]]
            ax.barh(
                y,
                vals,
                xerr=errs,
                color=colors,
                edgecolor="#333333",
                linewidth=0.4,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333", "capsize": 1.5},
            )
            if mname == "DS":
                ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.set_title(title, fontsize=15)
            ax.tick_params(axis="x", labelsize=14)
            ax.set_yticks(y)
            ax.set_yticklabels(g["label"].tolist(), fontsize=14)
            ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)

        fig.subplots_adjust(left=0.20, right=0.99, wspace=0.18)
        plt.savefig(
            out_dir / "Real_Detection_Performance.png",
            dpi=self.config.dpi,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

    def _plot_synthetic_cycle_time_profiles(self, cycle_df: pd.DataFrame, out_dir: Path) -> None:
        import matplotlib.pyplot as plt

        needed = {
            "experiment_id",
            "setting_code",
            "y_pred",
            "stat_name",
            "stat_value",
        }
        if cycle_df.empty or not needed.issubset(cycle_df.columns):
            return

        grp = (
            cycle_df.pivot_table(
                index=["experiment_id", "setting_code", "y_pred"],
                columns="stat_name",
                values="stat_value",
                aggfunc="first",
            )
            .reset_index()
        )
        grp.columns.name = None
        exp_col = "experiment_id"
        present = grp[exp_col].astype(str).unique().tolist()
        exp_order = [e for e in PAPER_EXP_ORDER if e in present]
        exp_order += [e for e in present if e not in exp_order]
        if not exp_order:
            return

        stat_specs = [
            ("(a) CT Mean", "ct_mean"),
            ("(b) CT Standard Deviation", "ct_std"),
            ("(c) CT Minimum", "ct_min"),
            ("(d) CT Median", "ct_median"),
            ("(e) CT Maximum", "ct_max"),
        ]
        labels = [_get_experiment_label(e) for e in exp_order]
        angles = np.linspace(0, 2 * np.pi, len(exp_order), endpoint=False)
        angles = np.concatenate([angles, angles[:1]])

        fig, axes = plt.subplots(
            1, 5, figsize=(PAGE_WIDTH_INCH, 3.2), subplot_kw={"projection": "polar"}
        )
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])

        def _vec_for(label: int, col: str) -> np.ndarray:
            sub = grp[grp["y_pred"] == label][[exp_col, col]].copy()
            sub[exp_col] = sub[exp_col].astype(str)
            sub = sub.set_index(exp_col).reindex(exp_order)
            vals = (
                pd.to_numeric(sub[col], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            return np.concatenate([vals, vals[:1]])

        for ax, (title, col) in zip(axes, stat_specs):
            v0 = _vec_for(0, col)
            v1 = _vec_for(1, col)
            rmax = float(np.nanmax(np.concatenate([v0[:-1], v1[:-1]])))
            if not np.isfinite(rmax) or rmax <= 0:
                rmax = 1.0

            ax.set_ylim(0, rmax)
            ax.set_theta_offset(np.pi / 2)
            ax.set_theta_direction(-1)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(labels, fontsize=14)
            ax.tick_params(axis="x", pad=6)
            ax.set_yticks([])
            ax.tick_params(axis="y", labelsize=14, pad=1)

            ax.plot(
                angles,
                v0,
                color=BLUE_DARK,
                linewidth=1.5,
                marker="o",
                markersize=3,
                label="Label = 0",
            )
            ax.plot(
                angles,
                v1,
                color=RED_DARK,
                linewidth=1.5,
                marker="o",
                markersize=3,
                label="Label = 1",
            )
            ax.fill(angles, v0, color=BLUE_LIGHT, alpha=0.20)
            ax.fill(angles, v1, color=RED_LIGHT, alpha=0.20)
            ax.set_title(title, fontsize=15, pad=10)
            ax.text(
                np.deg2rad(92),
                rmax,
                f"{rmax:.2f}",
                fontsize=14,
                ha="center",
                va="bottom",
            )
            ax.grid(True, linewidth=0.6, alpha=0.5)

        handles = [
            plt.Line2D([0], [0], color=BLUE_DARK, lw=1.5, label="Label = 0"),
            plt.Line2D([0], [0], color=RED_DARK, lw=1.5, label="Label = 1"),
        ]
        fig.legend(
            handles=handles,
            title="Predicted Class Label",
            loc="center left",
            bbox_to_anchor=(0.915, 0.5),
            fontsize=14,
            title_fontsize=14,
            frameon=True,
            borderaxespad=0.2,
        )
        plt.tight_layout(rect=[0, 0, 0.91, 1.0])
        plt.savefig(
            out_dir / "Synthetic_Cycle_Time_Profiles.png",
            dpi=self.config.dpi,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

    def _plot_real_cycle_time_profiles(self, real_cycle_df: pd.DataFrame, out_dir: Path) -> None:
        import matplotlib.pyplot as plt

        need = {"setting_code", "y_pred", "stat_name", "stat_value"}
        if real_cycle_df.empty or not need.issubset(set(real_cycle_df.columns)):
            return

        cycle_profile_df = (
            real_cycle_df.pivot_table(
                index=["setting_code", "y_pred"],
                columns="stat_name",
                values="stat_value",
                aggfunc="first",
            )
            .reset_index()
        )
        cycle_profile_df.columns.name = None
        setting_order = ["BPIC12_SIMOD", "BPIC12_ServiceMiner", "BPIC17_SIMOD", "BPIC17_ServiceMiner"]
        exp_order = [s for s in setting_order if s in set(cycle_profile_df["setting_code"].astype(str).tolist())]
        if not exp_order:
            exp_order = cycle_profile_df["setting_code"].astype(str).dropna().unique().tolist()
        if not exp_order or len(exp_order) < 4:
            return
        labels = [s.replace("BPIC", "").replace("_", "-") for s in exp_order]
        angles = np.linspace(0, 2 * np.pi, len(exp_order), endpoint=False)
        angles = np.concatenate([angles, angles[:1]])

        stat_specs = [
            ("(a) CT Mean", "ct_mean"),
            ("(b) CT Standard Deviation", "ct_std"),
            ("(c) CT Minimum", "ct_min"),
            ("(d) CT Median", "ct_median"),
            ("(e) CT Maximum", "ct_max"),
        ]

        fig, axes = plt.subplots(
            1, 5, figsize=(PAGE_WIDTH_INCH, 3.2), sharey=False
        )
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])

        def _vec_for(label_value: int, col: str) -> np.ndarray:
            label_rows = cycle_profile_df[cycle_profile_df["y_pred"] == label_value][["setting_code", col]].copy()
            label_rows["setting_code"] = label_rows["setting_code"].astype(str)
            label_rows = label_rows.set_index("setting_code").reindex(exp_order)
            values = (
                pd.to_numeric(label_rows[col], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            return values

        for ax, (title, col) in zip(axes, stat_specs):
            v1 = _vec_for(1, col)
            v0 = _vec_for(0, col)
            x = np.arange(len(exp_order), dtype=float)
            w = 0.36
            ax.bar(x - w / 2, v1, width=w, color=RED_LIGHT, edgecolor="#333333", linewidth=0.7)
            ax.bar(x + w / 2, v0, width=w, color=BLUE_LIGHT, edgecolor="#333333", linewidth=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=14)
            ax.grid(axis="y", linewidth=0.5, alpha=0.4)
            ax.set_title(title, fontsize=15, pad=10)
            ax.tick_params(axis="y", labelsize=14)

        handles = [
            plt.Line2D([0], [0], color=RED_LIGHT, lw=8, label="Label = 1"),
            plt.Line2D([0], [0], color=BLUE_LIGHT, lw=8, label="Label = 0"),
        ]
        fig.legend(
            handles=handles,
            title="Predicted Class Label",
            loc="center left",
            bbox_to_anchor=(0.915, 0.5),
            fontsize=14,
            title_fontsize=14,
            frameon=True,
            borderaxespad=0.2,
        )
        plt.tight_layout(rect=[0, 0, 0.91, 1.0])
        plt.savefig(
            out_dir / "Real_Cycle_Time_Profiles.png",
            dpi=self.config.dpi,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

    def _build_real_cycle_time_profiles(
        self,
        *,
        real_bpic12_report: Path,
        real_bpic17_report: Path,
    ) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        for path in [real_bpic12_report, real_bpic17_report]:
            parts.append(_validate_report_cycle(_read_report_sheet(path, "Cycle_Time_By_Label")))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # ------------------------------------------------------------------
    # Attribution and internal-pattern figures
    # ------------------------------------------------------------------

    def _plot_real_aspect_contribution_rankings(
        self,
        *,
        real_bpic12_report: Path,
        real_bpic17_report: Path,
        out_dir: Path,
    ) -> None:
        import matplotlib.pyplot as plt

        def _canon_method_label(value: object) -> str:
            s = str(value)
            low = s.lower()
            if "12" in low and "simod" in low:
                return "BPIC12-SIMOD"
            if "12" in low and ("serviceminer" in low or "service_miner" in low):
                return "BPIC12-ServiceMiner"
            if "17" in low and "simod" in low:
                return "BPIC17-SIMOD"
            if "17" in low and ("serviceminer" in low or "service_miner" in low):
                return "BPIC17-ServiceMiner"
            return s

        def _load_run_rank(xlsx: Path) -> pd.DataFrame:
            df = _validate_report_attr(_read_report_sheet(xlsx, "Aspect_Attribution"))
            df = df.copy()
            df["method_name"] = df["experiment_id"].map(_canon_method_label)
            return df

        d12 = _load_run_rank(real_bpic12_report)
        d17 = _load_run_rank(real_bpic17_report)
        df_all = pd.concat([d12, d17], ignore_index=True)
        if df_all.empty:
            raise ValueError(
                "Real attribution plot received no Group_Importance rows from the provided summaries."
            )

        rows = []
        for m, sub in df_all.groupby("method_name"):
            for asp, raw_aspect in [
                ("Arrival", "arrival"),
                ("Processing", "processing"),
                ("Resource", "resource"),
            ]:
                s = pd.to_numeric(
                    sub.loc[sub["aspect"].astype(str) == raw_aspect, "rank_value"],
                    errors="coerce",
                ).dropna()
                if s.empty:
                    continue
                rows.append(
                    {
                        "method_name": m,
                        "aspect": asp,
                        "mean": float(s.mean()),
                        "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                    }
                )
        agg = pd.DataFrame(rows)
        if agg.empty:
            return
        pref = [
            "BPIC12-SIMOD",
            "BPIC12-ServiceMiner",
            "BPIC17-SIMOD",
            "BPIC17-ServiceMiner",
        ]
        methods = [m for m in pref if m in set(agg["method_name"].tolist())] + [
            m for m in agg["method_name"].tolist() if m not in pref
        ]
        methods = list(dict.fromkeys(methods))
        agg["method_name"] = pd.Categorical(
            agg["method_name"], categories=methods, ordered=True
        )
        pivot_mean = agg.pivot_table(
            index="method_name",
            columns="aspect",
            values="mean",
            aggfunc="mean",
            observed=False,
        ).reindex(index=methods, columns=["Arrival", "Processing", "Resource"])
        pivot_std = (
            agg.pivot_table(
                index="method_name",
                columns="aspect",
                values="std",
                aggfunc="mean",
                observed=False,
            )
            .reindex(index=methods, columns=["Arrival", "Processing", "Resource"])
            .fillna(0.0)
        )

        fig, axes = plt.subplots(1, 4, figsize=(PAGE_WIDTH_INCH, 3.2), sharey=True)
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])
        aspect_order = ["Arrival", "Processing", "Resource"]
        aspect_colors = [BLUE_LIGHT, RED_LIGHT, GREEN_LIGHT]
        x = np.arange(len(aspect_order))
        for i, method in enumerate(methods[:4]):
            ax = axes[i]
            vals = (
                pd.to_numeric(pivot_mean.loc[method], errors="coerce")
                .fillna(0.0)
                .to_numpy()
            )
            errs = (
                pd.to_numeric(pivot_std.loc[method], errors="coerce")
                .fillna(0.0)
                .to_numpy()
            )
            ax.bar(
                x,
                vals,
                yerr=errs,
                color=aspect_colors,
                edgecolor="#333333",
                linewidth=0.8,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333", "capsize": 1.5},
            )
            ax.set_title(f"({chr(97 + i)}) {method}", fontsize=15)
            ax.set_xticks(x)
            ax.set_xticklabels(aspect_order, rotation=50, ha="right", fontsize=14)
            ax.tick_params(axis="y", labelsize=14)
            ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
            if i == 0:
                ax.set_ylabel("Ranking", fontsize=15)
        for j in range(len(methods), 4):
            axes[j].axis("off")
        plt.tight_layout()
        plt.savefig(
            out_dir / "Real_Aspect_Contribution_Rankings.png",
            dpi=self.config.dpi,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)

    def _plot_internal_pattern_figures(
        self,
        fig57: pd.DataFrame,
        out_dir: Path,
        real_fig7_long: pd.DataFrame | None = None,
        fig5_long: pd.DataFrame | None = None,
    ) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        plt.rcParams["figure.dpi"] = 150
        plt.rcParams["savefig.dpi"] = 300
        plt.rcParams["axes.spines.top"] = False
        plt.rcParams["axes.spines.right"] = False

        required_synth = {"experiment_id", "aspect", "feature_name", "share", "direction", "rank"}
        df_long = pd.DataFrame()
        if fig5_long is not None and not fig5_long.empty:
            if not required_synth.issubset(set(fig5_long.columns)):
                raise ValueError(
                    "Synthetic internal-pattern data is missing columns: "
                    f"{sorted(required_synth - set(fig5_long.columns))}"
                )
            df_long = fig5_long.copy()

        if not df_long.empty:
            fc = DEFAULT_FONT_CFG
            feature_names = [
                f
                for f in dict.fromkeys(df_long["feature_name"].tolist())
                if f != "Others"
            ]
            feat_weights = (
                df_long.groupby("feature_name", as_index=False)["share"]
                .sum()
                .set_index("feature_name")["share"]
                .to_dict()
            )
            feature_color = _build_feature_color_map(feature_names, feat_weights)
            others_color = "#d3d3d3"

            present = set(df_long["experiment_id"].astype(str).tolist())
            exp_map_keys = list(EXP_LABEL_MAP.keys())
            exps_arrival = [e for e in exp_map_keys if e.startswith("A_") and e in present]
            exps_proc = [e for e in exp_map_keys if e.startswith("P_") and e in present]
            exps_res = [e for e in exp_map_keys if e.startswith("R_") and e in present]
            exps_ar = [e for e in ["AR_A1p5_R0p5"] if e in present]
            exps_ap = [e for e in ["AP_A1p5_P1p5"] if e in present]

            groups = [
                ("(a) Arrival", ["arrival"], exps_arrival, "Arrival PC1 Loadings"),
                (
                    "(b) Processing",
                    ["processing"],
                    exps_proc,
                    "Processing PC1 Loadings",
                ),
                ("(c) Resource", ["resource"], exps_res, "Resource PC1 Loadings"),
                (
                    "(d) Arrival–Resource",
                    ["arrival", "resource"],
                    exps_ar,
                    "Mixed PC1 Loadings",
                ),
                (
                    "(e) Arrival–Processing",
                    ["arrival", "processing"],
                    exps_ap,
                    "Mixed PC1 Loadings",
                ),
            ]

            def _render_fig5(group_subset: list[tuple[str, list[str], list[str], str]], out_name: str) -> None:
                n_panels = len(group_subset)
                if n_panels == 0:
                    return
                if out_name in {
                    "Synthetic_Intra_Aspect_Patterns_Individual_Configurations.png",
                    "Synthetic_Intra_Aspect_Patterns_Joint_Configurations.png",
                }:
                    fig_h = 5.2
                else:
                    fig_h = 4.0
                fig = plt.figure(figsize=(PAGE_WIDTH_INCH, fig_h), constrained_layout=True)
                width_ratios = [1.0] * n_panels + [1.05]
                gs = fig.add_gridspec(1, n_panels + 1, width_ratios=width_ratios, wspace=0.16)
                axes = [fig.add_subplot(gs[0, i]) for i in range(n_panels)]
                ax_leg = fig.add_subplot(gs[0, n_panels])
                ax_leg.axis("off")
                used_dirs: set[str] = set()
                used_features: set[str] = set()
                used_others = False

                for ax, (title, aspects, exp_list, ylabel) in zip(axes, group_subset):
                    if not exp_list:
                        ax.set_title(title, fontsize=fc["panel_title"])
                        ax.set_xticks([])
                        ax.set_yticks([])
                        continue

                    mixed_aspect_panel = len(exp_list) == 1 and len(aspects) == 2
                    if mixed_aspect_panel:
                        x = np.arange(len(aspects))
                        bottoms = np.zeros(len(aspects))
                    else:
                        x = np.arange(len(exp_list))
                        bottoms = np.zeros(len(exp_list))
                    sub_panel = df_long[
                        df_long["experiment_id"].isin(exp_list)
                        & df_long["aspect"].isin(aspects)
                    ].copy()
                    sub_panel["is_others"] = (
                        sub_panel["feature_name"] == "Others"
                    ).astype(int)
                    sub_panel = sub_panel.sort_values(
                        ["experiment_id", "aspect", "is_others", "rank"]
                    )
                    present_panel = sub_panel.copy()
                    present_panel["share_num"] = pd.to_numeric(
                        present_panel["share"], errors="coerce"
                    ).fillna(0.0)
                    present_panel = present_panel[present_panel["share_num"] > 0]
                    if not present_panel.empty:
                        for _, rr in present_panel.iterrows():
                            feat_name = str(rr.get("feature_name", ""))
                            if feat_name == "Others":
                                used_others = True
                            elif feat_name in feature_names:
                                used_features.add(feat_name)
                            legend_key = _dir_to_legend_key(rr.get("direction", np.nan))
                            if legend_key is not None:
                                used_dirs.add(legend_key)

                    for feat in feature_names + ["Others"]:
                        vals = []
                        hatches = []
                        if mixed_aspect_panel:
                            exp = exp_list[0]
                            for asp in aspects:
                                dfe = sub_panel[
                                    (sub_panel["experiment_id"] == exp)
                                    & (sub_panel["aspect"] == asp)
                                    & (sub_panel["feature_name"] == feat)
                                ]
                                if dfe.empty:
                                    vals.append(0.0)
                                    hatches.append("")
                                else:
                                    vals.append(
                                        float(
                                            pd.to_numeric(dfe["share"], errors="coerce")
                                            .fillna(0.0)
                                            .sum()
                                        )
                                    )
                                    hatches.append(
                                        _dir_to_hatch_pms(dfe["direction"].iloc[0])
                                    )
                        else:
                            for exp in exp_list:
                                dfe = sub_panel[
                                    (sub_panel["experiment_id"] == exp)
                                    & (sub_panel["feature_name"] == feat)
                                ]
                                if dfe.empty:
                                    vals.append(0.0)
                                    hatches.append("")
                                else:
                                    vals.append(
                                        float(
                                            pd.to_numeric(dfe["share"], errors="coerce")
                                            .fillna(0.0)
                                            .sum()
                                        )
                                    )
                                    hatches.append(
                                        _dir_to_hatch_pms(dfe["direction"].iloc[0])
                                    )
                        color = (
                            others_color
                            if feat == "Others"
                            else feature_color.get(feat, "#cccccc")
                        )
                        bars = ax.bar(
                            x,
                            vals,
                            bottom=bottoms,
                            color=color,
                            edgecolor="black",
                            linewidth=0.3,
                        )
                        for b, h in zip(bars, hatches):
                            if h:
                                b.set_hatch("++" if h == "++" else "--")
                            else:
                                b.set_hatch("")
                        bottoms += np.array(vals, dtype=float)

                    ax.set_title(title, fontsize=fc["panel_title"])
                    ax.set_ylabel(ylabel, fontsize=fc["axis_label"])
                    ax.set_xticks(x)
                    if mixed_aspect_panel:
                        ax.set_xticklabels(
                            [a.capitalize() for a in aspects],
                            rotation=50,
                            ha="right",
                            fontsize=fc["tick_label"],
                        )
                    else:
                        ax.set_xticklabels(
                            [_get_experiment_label(e) for e in exp_list],
                            rotation=50,
                            ha="right",
                            fontsize=fc["tick_label"],
                        )
                    ax.set_ylim(0, 1.0)
                    ax.tick_params(axis="y", labelsize=fc["tick_label"])

                dir_handles = []
                if "pos" in used_dirs:
                    dir_handles.append(
                        Patch(
                            facecolor="white",
                            edgecolor="black",
                            hatch="++",
                            label="Positive Direction (Simulation > Real)",
                        )
                    )
                if "neg" in used_dirs:
                    dir_handles.append(
                        Patch(
                            facecolor="white",
                            edgecolor="black",
                            hatch="--",
                            label="Negative Direction (Simulation < Real)",
                        )
                    )
                if "none" in used_dirs:
                    dir_handles.append(
                        Patch(
                            facecolor="white",
                            edgecolor="black",
                            hatch="",
                            label="No Direction",
                        )
                    )

                feat_ncol = 1
                feat_handles = [
                    Patch(facecolor=feature_color[f], edgecolor="black", label=f)
                    for f in feature_names
                    if f in used_features
                ]
                if used_others:
                    feat_handles.append(
                        Patch(facecolor=others_color, edgecolor="black", label="Others")
                    )
                if dir_handles:
                    leg1 = ax_leg.legend(
                        handles=dir_handles,
                        title="Direction",
                        loc="upper left",
                        fontsize=fc["legend"],
                        title_fontsize=fc["legend_title"],
                        frameon=True,
                        borderaxespad=0.2,
                    )
                    ax_leg.add_artist(leg1)
                if feat_handles:
                    ax_leg.legend(
                        handles=feat_handles,
                        title="Feature",
                        loc="lower left",
                        bbox_to_anchor=(0.0, -0.04),
                        fontsize=fc["legend"],
                        title_fontsize=fc["legend_title"],
                        frameon=True,
                        borderaxespad=0.2,
                        ncol=feat_ncol,
                    )
                plt.savefig(
                    out_dir / out_name,
                    dpi=self.config.dpi,
                    bbox_inches="tight",
                    pad_inches=0.02,
                )
                plt.close(fig)

            _render_fig5(
                groups[:3],
                "Synthetic_Intra_Aspect_Patterns_Individual_Configurations.png",
            )
            de_groups = [
                ("(a) Arrival–Resource", ["arrival", "resource"], exps_ar, "Mixed PC1 Loadings"),
                ("(b) Arrival–Processing", ["arrival", "processing"], exps_ap, "Mixed PC1 Loadings"),
            ]
            _render_fig5(
                de_groups,
                "Synthetic_Intra_Aspect_Patterns_Joint_Configurations.png",
            )

        if real_fig7_long is None or real_fig7_long.empty:
            return

        real_df = real_fig7_long.copy()
        required_real = {
            "experiment_id",
            "aspect",
            "feature_name",
            "share",
            "direction",
            "rank",
        }
        if not required_real.issubset(set(real_df.columns)):
            raise ValueError(
                "Real internal-pattern data is missing columns: "
                f"{sorted(required_real - set(real_df.columns))}"
            )
        real_df["experiment_id"] = real_df["experiment_id"].astype(str)
        real_df["aspect"] = real_df["aspect"].astype(str).str.lower()
        real_df = real_df[
            real_df["aspect"].isin(["arrival", "processing", "resource"])
        ].copy()
        if real_df.empty:
            raise ValueError("Real internal-pattern data is empty after aspect filtering.")
        real_candidates = sorted(set(real_df["experiment_id"].tolist()))

        def _match(
            names: list[str], *, has12: bool, has17: bool, simod: bool
        ) -> str | None:
            for n in names:
                low = n.lower()
                cond_bpic = (("12" in low) if has12 else True) and (
                    ("17" in low) if has17 else True
                )
                if not cond_bpic:
                    continue
                if simod and "simod" in low:
                    return n
                if (not simod) and ("serviceminer" in low or "service_miner" in low):
                    return n
            return None

        ordered_real = [
            _match(real_candidates, has12=True, has17=False, simod=True),
            _match(real_candidates, has12=True, has17=False, simod=False),
            _match(real_candidates, has12=False, has17=True, simod=True),
            _match(real_candidates, has12=False, has17=True, simod=False),
        ]
        if any(x is None for x in ordered_real):
            raise ValueError(
                "Real internal-pattern figures require experiments containing BPIC12/BPIC17 + SIMOD/ServiceMiner. "
                f"Detected experiment_id values: {real_candidates}"
            )
        ordered_real = [str(x) for x in ordered_real]

        df_real = real_df[real_df["experiment_id"].isin(ordered_real)].copy()
        if df_real.empty:
            raise ValueError(
                "No real internal-pattern rows matched the expected BPIC12/BPIC17 + tool ordering."
            )
        df_real = _limit_top_features_with_others(df_real, top_k=3)

        fc = DEFAULT_FONT_CFG
        others_color = "#d3d3d3"
        aspects = ["arrival", "processing", "resource"]
        x = np.arange(len(aspects))

        def _title_for_exp(e: str) -> str:
            low = e.lower()
            if "12" in low and "simod" in low:
                return "BPIC12 - SIMOD"
            if "12" in low and ("serviceminer" in low or "service_miner" in low):
                return "BPIC12 - ServiceMiner"
            if "17" in low and "simod" in low:
                return "BPIC17 - SIMOD"
            if "17" in low and ("serviceminer" in low or "service_miner" in low):
                return "BPIC17 - ServiceMiner"
            return e

        for i, exp in enumerate(ordered_real):
            sub = df_real[df_real["experiment_id"] == exp].copy()
            if sub.empty:
                continue
            sub["is_others"] = (sub["feature_name"] == "Others").astype(int)
            sub = sub.sort_values(["aspect", "is_others", "rank"])
            feat_local = [
                f for f in dict.fromkeys(sub["feature_name"].tolist()) if f != "Others"
            ]
            feat_weights_local = (
                sub.groupby("feature_name", as_index=False)["share"]
                .sum()
                .set_index("feature_name")["share"]
                .to_dict()
            )
            local_color_map = _build_feature_color_map(feat_local, feat_weights_local)

            fig7 = plt.figure(figsize=(PAGE_WIDTH_INCH * 0.58, 3.6))
            ax = fig7.add_axes([0.08, 0.16, 0.36, 0.76])
            ax7_leg = fig7.add_axes([0.46, 0.08, 0.52, 0.84])
            ax7_leg.axis("off")

            bottoms = np.zeros(len(aspects))
            for feat in feat_local + ["Others"]:
                vals = []
                hatches = []
                for asp in aspects:
                    d = sub[(sub["aspect"] == asp) & (sub["feature_name"] == feat)]
                    if d.empty:
                        vals.append(0.0)
                        hatches.append("")
                    else:
                        vals.append(
                            float(
                                pd.to_numeric(d["share"], errors="coerce")
                                .fillna(0.0)
                                .sum()
                            )
                        )
                        hatches.append(
                            _dir_to_hatch_pms(d["direction"].iloc[0])
                        )
                color = (
                    others_color
                    if feat == "Others"
                    else local_color_map.get(feat, "#999999")
                )
                bars = ax.bar(
                    x,
                    vals,
                    bottom=bottoms,
                    width=0.82,
                    color=color,
                    edgecolor="black",
                    linewidth=0.3,
                )
                for b, h in zip(bars, hatches):
                    if h:
                        b.set_hatch("++" if h == "++" else "--")
                    else:
                        b.set_hatch("")
                bottoms += np.array(vals, dtype=float)

            ax.set_title(f"({chr(97 + i)}) {_title_for_exp(exp)}", fontsize=15)
            ax.set_xticks(x)
            ax.set_xticklabels(["Arrival", "Processing", "Resource"], fontsize=14)
            ax.set_ylim(0, 1.0)
            ax.tick_params(axis="y", labelsize=14)
            ax.set_ylabel("PC1 loadings", fontsize=15)

            dir_handles7 = [
                Patch(
                    facecolor="white",
                    edgecolor="black",
                    hatch="++",
                    label="Positive Direction (Simulation > Real)",
                ),
                Patch(
                    facecolor="white",
                    edgecolor="black",
                    hatch="--",
                    label="Negative Direction (Simulation < Real)",
                ),
                Patch(
                    facecolor="white", edgecolor="black", hatch="", label="No Direction"
                ),
            ]
            feat_ncol7 = 1 if len(feat_local) <= 9 else 2
            feat_handles7 = [
                Patch(facecolor=local_color_map[f], edgecolor="black", label=f)
                for f in feat_local
            ] + [Patch(facecolor=others_color, edgecolor="black", label="Others")]
            leg1_7 = ax7_leg.legend(
                handles=dir_handles7,
                title="Direction",
                loc="upper left",
                fontsize=fc["legend"],
                title_fontsize=fc["legend_title"],
                frameon=True,
                borderaxespad=0.2,
            )
            ax7_leg.add_artist(leg1_7)
            ax7_leg.legend(
                handles=feat_handles7,
                title="Feature",
                loc="lower left",
                fontsize=fc["legend"],
                title_fontsize=fc["legend_title"],
                frameon=True,
                borderaxespad=0.2,
                ncol=feat_ncol7,
            )
            plt.close(fig7)

        def _render_pair_figure(pair: list[str], start_letter_idx: int, out_name: str) -> None:
            pair_df = df_real[df_real["experiment_id"].isin(pair)].copy()
            if pair_df.empty:
                return
            feat_pair = [
                f for f in dict.fromkeys(pair_df["feature_name"].tolist()) if f != "Others"
            ]
            pair_weights = (
                pair_df.groupby("feature_name", as_index=False)["share"]
                .sum()
                .set_index("feature_name")["share"]
                .to_dict()
            )
            pair_color_map = _build_feature_color_map(feat_pair, pair_weights)

            pair_h = 5.4 if out_name == "Real_Intra_Aspect_Patterns_BPIC17.png" else 5.2
            fig_pair = plt.figure(figsize=(PAGE_WIDTH_INCH, pair_h))
            ax_l = fig_pair.add_axes([0.05, 0.14, 0.24, 0.82])
            ax_r = fig_pair.add_axes([0.33, 0.14, 0.24, 0.82])
            ax_leg = fig_pair.add_axes([0.60, 0.04, 0.39, 0.92])
            ax_leg.axis("off")
            axes_pair = [ax_l, ax_r]
            used_dirs: set[str] = set()
            used_features: set[str] = set()
            used_others = False

            for idx, (ax, exp) in enumerate(zip(axes_pair, pair)):
                sub = pair_df[pair_df["experiment_id"] == exp].copy()
                sub["is_others"] = (sub["feature_name"] == "Others").astype(int)
                sub = sub.sort_values(["aspect", "is_others", "rank"])
                present_sub = sub.copy()
                present_sub["share_num"] = pd.to_numeric(
                    present_sub["share"], errors="coerce"
                ).fillna(0.0)
                present_sub = present_sub[present_sub["share_num"] > 0]
                if not present_sub.empty:
                    for _, rr in present_sub.iterrows():
                        feat_name = str(rr.get("feature_name", ""))
                        if feat_name == "Others":
                            used_others = True
                        elif feat_name in feat_pair:
                            used_features.add(feat_name)
                        hatch_key = _dir_to_hatch_pms(rr.get("direction", ""))
                        if hatch_key == "++":
                            used_dirs.add("pos")
                        elif hatch_key == "--":
                            used_dirs.add("neg")
                        else:
                            used_dirs.add("none")
                bottoms = np.zeros(len(aspects))

                for feat in feat_pair + ["Others"]:
                    vals = []
                    hatches = []
                    for asp in aspects:
                        d = sub[(sub["aspect"] == asp) & (sub["feature_name"] == feat)]
                        if d.empty:
                            vals.append(0.0)
                            hatches.append("")
                        else:
                            vals.append(
                                float(
                                    pd.to_numeric(d["share"], errors="coerce")
                                    .fillna(0.0)
                                    .sum()
                                )
                            )
                            hatches.append(
                                _dir_to_hatch_pms(d["direction"].iloc[0])
                            )
                    color = (
                        others_color
                        if feat == "Others"
                        else pair_color_map.get(feat, "#999999")
                    )
                    bars = ax.bar(
                        x,
                        vals,
                        bottom=bottoms,
                        width=0.82,
                        color=color,
                        edgecolor="black",
                        linewidth=0.3,
                    )
                    for b, h in zip(bars, hatches):
                        if h:
                            b.set_hatch("++" if h == "++" else "--")
                        else:
                            b.set_hatch("")
                    bottoms += np.array(vals, dtype=float)

                ax.set_title(
                    f"({chr(97 + start_letter_idx + idx)}) {_title_for_exp(exp)}",
                    fontsize=15,
                )
                ax.set_xticks(x)
                ax.set_xticklabels(["Arrival", "Processing", "Resource"], fontsize=14)
                ax.set_ylim(0, 1.0)
                ax.tick_params(axis="y", labelsize=14)
                ax.set_ylabel("PC1 loadings", fontsize=15)

            dir_handles = []
            if "pos" in used_dirs:
                dir_handles.append(
                    Patch(
                        facecolor="white",
                        edgecolor="black",
                        hatch="++",
                        label="Positive Direction (Simulation > Real)",
                    )
                )
            if "neg" in used_dirs:
                dir_handles.append(
                    Patch(
                        facecolor="white",
                        edgecolor="black",
                        hatch="--",
                        label="Negative Direction (Simulation < Real)",
                    )
                )
            if "none" in used_dirs:
                dir_handles.append(
                    Patch(
                        facecolor="white",
                        edgecolor="black",
                        hatch="",
                        label="No Direction",
                    )
                )
            feat_handles = [
                Patch(facecolor=pair_color_map[f], edgecolor="black", label=f)
                for f in feat_pair
                if f in used_features
            ]
            if used_others:
                feat_handles.append(
                    Patch(facecolor=others_color, edgecolor="black", label="Others")
                )

            if dir_handles:
                leg1 = ax_leg.legend(
                    handles=dir_handles,
                    title="Direction",
                    loc="upper left",
                    fontsize=fc["legend"],
                    title_fontsize=fc["legend_title"],
                    frameon=True,
                    borderaxespad=0.2,
                )
                ax_leg.add_artist(leg1)
            if feat_handles:
                ax_leg.legend(
                    handles=feat_handles,
                    title="Feature",
                    loc="lower left",
                    fontsize=fc["legend"],
                    title_fontsize=fc["legend_title"],
                    frameon=True,
                    borderaxespad=0.2,
                    ncol=1,
                )
            plt.savefig(
                out_dir / out_name,
                dpi=self.config.dpi,
                bbox_inches="tight",
                pad_inches=0.02,
            )
            plt.close(fig_pair)

        if len(ordered_real) >= 2:
            _render_pair_figure(
                ordered_real[:2], 0, "Real_Intra_Aspect_Patterns_BPIC12.png"
            )
        if len(ordered_real) >= 4:
            _render_pair_figure(
                ordered_real[2:4], 0, "Real_Intra_Aspect_Patterns_BPIC17.png"
            )

def build_time_reports(
    *,
    summary_xlsx: Path | None,
    figures_dir: Path,
    real_summary_files: list[Path] | None = None,
) -> Path:
    return ReportBuilder(ReportConfig()).build(
        summary_xlsx=summary_xlsx,
        figures_dir=figures_dir,
        real_summary_files=real_summary_files,
    )
