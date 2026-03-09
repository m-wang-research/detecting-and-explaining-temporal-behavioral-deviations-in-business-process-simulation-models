"""Feature extraction for time data."""

import re
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

FEATURE_GROUPS = {
    "arrival": "Arrival",
    "processing": "Processing",
    "resource": "Resource",
    "context": "Context",
}


_COLUMN_TO_GROUP: Dict[str, str] = {}


# ---------- utilities ----------
def _safe_to_datetime(s):
    dt = pd.to_datetime(s, utc=True, errors="coerce")
    return dt.dt.tz_convert(None)


def _cv(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if not np.isfinite(sd) or mu == 0:
        return np.nan
    return sd / mu


def _skew_kurt(x: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return np.nan, np.nan
    m = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    if not np.isfinite(s) or s == 0:
        return np.nan, np.nan
    m3 = float(np.mean((x - m) ** 3))
    m4 = float(np.mean((x - m) ** 4))
    return m3 / (s**3), m4 / (s**4)


def _p90(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.percentile(x, 90))


def _p95(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.percentile(x, 95))


def _iqr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    q1 = float(np.percentile(x, 25))
    q3 = float(np.percentile(x, 75))
    return q3 - q1


def _compute_scale_features(
    values: np.ndarray, *, span_sec: float | None
) -> Dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    out = {
        "mean": float(np.nanmean(x)) if x.size else np.nan,
        "median": float(np.nanmedian(x)) if x.size else np.nan,
        "p90": _p90(x) if x.size else np.nan,
    }
    return out


def _compute_shape_features(values: np.ndarray) -> Dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    cv = _cv(x)
    sk, kt = _skew_kurt(x)
    return {"cv": cv, "skew": sk, "kurt": kt}


def _slugify_activity(name: str) -> str:
    s = name.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


# ---------- normalization ----------
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "task": "activity",
        "Activity": "activity",
        "Start_Time": "start_time",
        "End_Time": "end_time",
        "completion_time": "end_time",
    }
    df = df.copy()
    df.rename(
        columns={k: v for k, v in mapping.items() if k in df.columns}, inplace=True
    )
    df["start_time"] = _safe_to_datetime(df["start_time"])
    df["end_time"] = _safe_to_datetime(df["end_time"])
    bad_cases = (
        df.loc[df["start_time"].isna() | df["end_time"].isna(), "case_id"]
        .unique()
        .tolist()
    )
    if bad_cases:
        df = df[~df["case_id"].isin(bad_cases)].reset_index(drop=True)
    return df


def _build_case_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("case_id")
    case_start = g["start_time"].min()
    case_end = g["end_time"].max()
    ct_sec = (case_end - case_start).dt.total_seconds()
    case_df = (
        pd.DataFrame(
            {
                "case_id": case_start.index,
                "case_start": case_start.values,
                "case_end": case_end.values,
                "cycle_time_sec": ct_sec.values,
            }
        )
        .sort_values("case_start")
        .reset_index(drop=True)
    )
    case_df["prev_case_start"] = case_df["case_start"].shift(1)
    case_df["iat_sec"] = (
        case_df["case_start"] - case_df["prev_case_start"]
    ).dt.total_seconds()
    case_df["arrival_hour"] = case_df["case_start"].dt.hour.astype("Int64")
    case_df["arrival_dow"] = case_df["case_start"].dt.dayofweek.astype("Int64")
    return case_df


def _decorate_event_level(
    df: pd.DataFrame,
    *,
    add_repeat_suffix: bool = False,
) -> pd.DataFrame:
    df = df.sort_values(["case_id", "start_time"]).reset_index(drop=True)

    if add_repeat_suffix:
        occ_idx = df.groupby(["case_id", "activity"]).cumcount()
        df["activity"] = np.where(
            occ_idx == 0,
            df["activity"].astype(str),
            df["activity"].astype(str) + "_" + occ_idx.astype(str),
        )

    case_first = df.groupby("case_id")["start_time"].transform("min")
    df["hours_since_case_start"] = (
        ((df["start_time"] - case_first).dt.total_seconds() / 3600.0)
        .clip(lower=0)
        .fillna(0)
    )
    df["activity_start_hour"] = df["start_time"].dt.hour.astype("Int64")
    df["activity_end_hour"] = df["end_time"].dt.hour.astype("Int64")
    ref_day = df["start_time"].min().normalize()
    df["activity_start_day"] = (
        (df["start_time"].dt.normalize() - ref_day).dt.days + 1
    ).astype("Int64")
    df["activity_end_day"] = (
        (df["end_time"].dt.normalize() - ref_day).dt.days + 1
    ).astype("Int64")
    df["seq_in_case"] = df.groupby("case_id").cumcount()
    gsize = df.groupby("case_id")["seq_in_case"].transform("max").replace(0, 1)
    df["relative_pos"] = df["seq_in_case"] / gsize

    return df


# ---------- rolling window ----------
def _rolling_windows(n: int, W: int):
    for i in range(n):
        if i >= W - 1:
            yield (i - W + 1, i + 1)


# ---------- arrival ----------
def _build_arrival_features(
    case_df: pd.DataFrame, W: int, unit_div: float
) -> pd.DataFrame:
    n = len(case_df)
    iat = case_df["iat_sec"].astype("float64").values
    out = {
        "inter_arrival_time_mean": np.full(n, np.nan),
        "inter_arrival_time_median": np.full(n, np.nan),
        "inter_arrival_time_p90": np.full(n, np.nan),
        "inter_arrival_time_skew": np.full(n, np.nan),
        "inter_arrival_time_kurt": np.full(n, np.nan),
        "inter_arrival_time_scale_median": np.full(n, np.nan),
        "inter_arrival_time_scale_iqr": np.full(n, np.nan),
        "inter_arrival_time_shape_tail": np.full(n, np.nan),
        "arrival_hour": case_df["arrival_hour"].astype(float).values,
    }
    for i, (l, r) in enumerate(_rolling_windows(n, W)):
        w = iat[l:r]
        w = w[np.isfinite(w)]
        if w.size < max(10, int(0.5 * W)):
            continue
        span = (
            case_df.loc[r - 1, "case_start"] - case_df.loc[l, "case_start"]
        ).total_seconds()
        sc = _compute_scale_features(w, span_sec=span)
        sh = _compute_shape_features(w)
        out["inter_arrival_time_mean"][r - 1] = sc["mean"] / unit_div
        out["inter_arrival_time_median"][r - 1] = sc["median"] / unit_div
        out["inter_arrival_time_p90"][r - 1] = sc["p90"] / unit_div
        out["inter_arrival_time_skew"][r - 1] = sh["skew"]
        out["inter_arrival_time_kurt"][r - 1] = sh["kurt"]
        med = float(np.nanmedian(w)) if w.size else np.nan
        p95 = _p95(w)
        iqr = _iqr(w)
        out["inter_arrival_time_scale_median"][r - 1] = (
            med / unit_div if np.isfinite(med) else np.nan
        )
        out["inter_arrival_time_scale_iqr"][r - 1] = (
            iqr / unit_div if np.isfinite(iqr) else np.nan
        )
        if np.isfinite(med) and abs(med) > 1e-12 and np.isfinite(p95):
            out["inter_arrival_time_shape_tail"][r - 1] = p95 / med
        else:
            out["inter_arrival_time_shape_tail"][r - 1] = np.nan
    return pd.DataFrame(out)


# ---------- processing (by activity, window-aggregated) ----------
def _build_processing_duration_by_activity(
    df_events: pd.DataFrame, case_df: pd.DataFrame, W: int, unit_div: float
) -> pd.DataFrame:
    n = len(case_df)
    activities = df_events["activity"].dropna().astype(str).unique().tolist()
    activities = [a for a in activities if a != "arrive" and a != "complete"]
    actsafe = [_slugify_activity(a) for a in activities]
    out_cols = {}

    def _alloc(c):
        out_cols[c] = np.full(n, np.nan)

    for a in actsafe:
        _alloc(f"processing_duration_{a}_mean")
        _alloc(f"processing_duration_{a}_median")
        _alloc(f"processing_duration_{a}_p90")
        _alloc(f"processing_duration_{a}_skew")
        _alloc(f"processing_duration_{a}_kurt")
        _alloc(f"processing_duration_{a}_scale_median")
        _alloc(f"processing_duration_{a}_scale_iqr")
        _alloc(f"processing_duration_{a}_shape_tail")

    case_index = pd.Series(np.arange(n), index=case_df["case_id"]).to_dict()
    df_e = df_events[["case_id", "activity", "start_time", "end_time"]].copy()
    df_e["case_row"] = df_e["case_id"].map(case_index).astype("Int64")
    df_e = df_e.dropna(subset=["case_row"])
    df_e["case_row"] = df_e["case_row"].astype(int)
    df_e["duration_sec"] = (
        (df_e["end_time"] - df_e["start_time"]).dt.total_seconds().astype(float)
    )
    df_e = df_e[np.isfinite(df_e["duration_sec"])].copy()
    if df_e.empty:
        return pd.DataFrame(out_cols)

    act_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for a_raw in activities:
        sub = df_e[df_e["activity"] == a_raw]
        if sub.empty:
            continue
        rows = sub["case_row"].to_numpy(dtype=np.int64)
        vals = sub["duration_sec"].to_numpy(dtype=np.float64)
        order = np.argsort(rows, kind="mergesort")
        act_arrays[a_raw] = (rows[order], vals[order])

    min_required = max(1, int(0.01 * W))
    for l, r in _rolling_windows(n, W):
        out_idx = r - 1
        for a_raw, a in zip(activities, actsafe):
            arr_pair = act_arrays.get(a_raw)
            if arr_pair is None:
                continue
            rows, vals = arr_pair
            lo = int(np.searchsorted(rows, l, side="left"))
            hi = int(np.searchsorted(rows, r, side="left"))
            if hi <= lo:
                continue
            v = vals[lo:hi]
            if v.size < min_required:
                continue
            sc = _compute_scale_features(v, span_sec=None)
            sh = _compute_shape_features(v)
            out_cols[f"processing_duration_{a}_mean"][out_idx] = sc["mean"] / unit_div
            out_cols[f"processing_duration_{a}_median"][out_idx] = sc["median"] / unit_div
            out_cols[f"processing_duration_{a}_p90"][out_idx] = sc["p90"] / unit_div
            out_cols[f"processing_duration_{a}_skew"][out_idx] = sh["skew"]
            out_cols[f"processing_duration_{a}_kurt"][out_idx] = sh["kurt"]
            med = float(np.nanmedian(v)) if v.size else np.nan
            iqr = _iqr(v)
            p95 = _p95(v)
            out_cols[f"processing_duration_{a}_scale_median"][out_idx] = (
                med / unit_div if np.isfinite(med) else np.nan
            )
            out_cols[f"processing_duration_{a}_scale_iqr"][out_idx] = (
                iqr / unit_div if np.isfinite(iqr) else np.nan
            )
            if np.isfinite(med) and abs(med) > 1e-12 and np.isfinite(p95):
                out_cols[f"processing_duration_{a}_shape_tail"][out_idx] = p95 / med
            else:
                out_cols[f"processing_duration_{a}_shape_tail"][out_idx] = np.nan
    return pd.DataFrame(out_cols)


# ---------- resource ----------
def _build_resource_count(
    df_events: pd.DataFrame, case_df: pd.DataFrame, W: int
) -> pd.DataFrame:
    n = len(case_df)
    out = {"resource_count": np.full(n, np.nan)}

    case_index = pd.Series(np.arange(n), index=case_df["case_id"]).to_dict()
    df_e = df_events[["case_id", "resource"]].copy()
    df_e["case_row"] = df_e["case_id"].map(case_index).astype("Int64")
    df_e = df_e.dropna(subset=["case_row", "resource"])
    if df_e.empty:
        return pd.DataFrame(out)
    df_e["case_row"] = df_e["case_row"].astype(int)
    df_e["resource"] = df_e["resource"].astype(str)

    row_to_res = (
        df_e.groupby("case_row")["resource"].apply(list).to_dict()
    )
    freq: dict[str, int] = {}
    for l, r in _rolling_windows(n, W):
        out_idx = r - 1
        if l == 0:
            for rr in range(l, r):
                for res in row_to_res.get(rr, []):
                    freq[res] = freq.get(res, 0) + 1
        else:
            for res in row_to_res.get(l - 1, []):
                prev = freq.get(res, 0)
                if prev <= 1:
                    freq.pop(res, None)
                else:
                    freq[res] = prev - 1
            for res in row_to_res.get(r - 1, []):
                freq[res] = freq.get(res, 0) + 1
        if freq:
            out["resource_count"][out_idx] = float(len(freq))

    return pd.DataFrame(out)


# ---------- aggregate (uncontrolled alignment) ----------
def _build_align_car(case_df: pd.DataFrame, W: int) -> pd.DataFrame:
    n = len(case_df)
    arr_hour = case_df["arrival_hour"].astype("float64").values
    arrival_hour_cv = np.full(n, np.nan)
    for i, (l, r) in enumerate(_rolling_windows(n, W)):
        v = arr_hour[l:r]
        v = v[np.isfinite(v)]
        if v.size < max(5, int(0.3 * W)):
            continue
        hist, _ = np.histogram(v, bins=np.arange(25), range=(0, 24))
        arrival_hour_cv[r - 1] = _cv(hist)
    out = {"arrival_hour_cv": arrival_hour_cv}
    return pd.DataFrame(out)


def _build_align_ctd(case_df: pd.DataFrame, W: int, unit_div: float) -> pd.DataFrame:
    n = len(case_df)
    ct = case_df["cycle_time_sec"].astype("float64").values
    cycle_time_cv = np.full(n, np.nan)
    for i, (l, r) in enumerate(_rolling_windows(n, W)):
        w = ct[l:r]
        w = w[np.isfinite(w)]
        if w.size < max(10, int(0.5 * W)):
            continue
        cycle_time_cv[r - 1] = _cv(w)
    out = {"cycle_time_cv": cycle_time_cv, "cycle_time": ct / unit_div}
    return pd.DataFrame(out)


def _build_aggregate_wait_throughput_wip(
    df_events: pd.DataFrame, case_df: pd.DataFrame, W: int, unit_div: float
) -> pd.DataFrame:
    n = len(case_df)

    gaps = (
        df_events.sort_values(["case_id", "start_time"])
        .groupby("case_id")
        .apply(
            lambda g: (g["start_time"].iloc[1:].values - g["end_time"].iloc[:-1].values)
            .astype("timedelta64[s]")
            .astype(float)
        )
    )
    gaps_map = {cid: vals for cid, vals in gaps.items()}
    waiting_mean = np.full(n, np.nan)
    waiting_p90 = np.full(n, np.nan)
    for i, cid in enumerate(case_df["case_id"]):
        v = gaps_map.get(cid, None)
        if v is None or len(v) == 0:
            continue
        waiting_mean[i] = float(np.nanmean(v) / unit_div)
        waiting_p90[i] = float(np.nanpercentile(v, 90) / unit_div)

    thr_acts = np.full(n, np.nan)
    thr_cases = np.full(n, np.nan)
    wip_mid = np.full(n, np.nan)

    end_sorted = (
        df_events["end_time"]
        .dropna()
        .sort_values()
        .to_numpy(dtype="datetime64[ns]")
    )
    start_sorted = (
        df_events["start_time"]
        .dropna()
        .sort_values()
        .to_numpy(dtype="datetime64[ns]")
    )
    end_only_sorted = end_sorted

    case_starts = case_df["case_start"].to_numpy(dtype="datetime64[ns]")
    for l, r in _rolling_windows(n, W):
        out_idx = r - 1
        t0 = case_starts[l]
        t1 = case_starts[r - 1]
        thr_cases[out_idx] = float(r - l)
        lo_end = int(np.searchsorted(end_only_sorted, t0, side="left"))
        hi_end = int(np.searchsorted(end_only_sorted, t1, side="right"))
        thr_acts[out_idx] = float(max(0, hi_end - lo_end))
        t_mid = t0 + (t1 - t0) // 2
        n_start_le = int(np.searchsorted(start_sorted, t_mid, side="right"))
        n_end_lt = int(np.searchsorted(end_sorted, t_mid, side="left"))
        wip_mid[out_idx] = float(max(0, n_start_le - n_end_lt))

    ctd = _build_align_ctd(case_df, W, unit_div)

    return pd.DataFrame(
        {
            "cycle_time": ctd["cycle_time"].values,
            "cycle_time_cv": ctd["cycle_time_cv"].values,
            "waiting_mean": waiting_mean,
            "waiting_p90": waiting_p90,
            "throughput_window_activities": thr_acts,
            "throughput_window_cases": thr_cases,
            "wip_window_mid": wip_mid,
        }
    )


# ---------- column -> big group ----------
def _infer_feature_group(name: str) -> Tuple[str | None, str | None]:
    f = (name or "").strip().lower()

    if f.startswith("inter_arrival_time_"):
        return "arrival", None
    if f.startswith("inter_arrival_time_scale_"):
        return "arrival", None
    if f.startswith("inter_arrival_time_shape_"):
        return "arrival", None

    if f.startswith("processing_duration_"):
        return "processing", None
    if "_scale_" in f:
        return "processing", None
    if "_shape_" in f:
        return "processing", None

    if f in ("case_resource_count",):
        return "resource", None
    if f.startswith("act_active_resources_"):
        return "resource", None
    if f == "resource_count":
        return "resource", None
    if f == "activity_resource":
        return "resource", None

    if f in (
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
    ):
        return "context", None
    if f.startswith("hourly_density_cv_") or f.startswith("activity_start_hour_"):
        return "context", None
    if f.startswith("relative_position_cv_") or f.startswith("relative_phase_center_"):
        return "context", None
    if f.startswith("daily_occurrence_cv_") or f.startswith("dominant_period_days_"):
        return "context", None

    return None, None


# ---------- main feature builder (case-level, one row per case) ----------
def _build_all_features(
    df: pd.DataFrame,
    *,
    window_size: int | str | None = "auto",
    time_unit: str = "s",
    add_repeat_suffix: bool = False,
):
    df = _normalize_columns(df)
    df = _decorate_event_level(df, add_repeat_suffix=add_repeat_suffix)
    case_df = _build_case_table(df)

    unit_div = {"s": 1.0, "m": 60.0, "h": 3600.0}[time_unit]
    n_cases = len(case_df)

    if window_size is None or window_size == "auto":
        W = int(max(50, 0.2 * n_cases))
    else:
        W = int(window_size)
    W = max(1, min(W, n_cases))

    arrival_feat = _build_arrival_features(case_df, W, unit_div)
    processing_duration_act_feat = _build_processing_duration_by_activity(
        df, case_df, W, unit_div
    )
    window_active_res_total = _build_resource_count(df, case_df, W)
    car_align = _build_align_car(case_df, W)
    agg_wait_thr_wip = _build_aggregate_wait_throughput_wip(df, case_df, W, unit_div)

    case_feats = pd.concat(
        [
            arrival_feat,
            processing_duration_act_feat,
            window_active_res_total,
            car_align,
            agg_wait_thr_wip,
        ],
        axis=1,
    )

    case_feats.insert(0, "case_id", case_df["case_id"].values)

    _COLUMN_TO_GROUP.clear()
    for c in case_feats.columns:
        big, _ = _infer_feature_group(c)
        if big:
            _COLUMN_TO_GROUP[c] = big

    cols_keep = ["case_id"] + [
        c for c in case_feats.columns if c in _COLUMN_TO_GROUP
    ]
    df_feature = case_feats[cols_keep].copy()
    return df_feature


def build_feature_hierarchy(
    feature_group_big: Dict[str, str],
) -> Dict[str, List[str]]:
    hier: Dict[str, List[str]] = {}
    for feat, big in feature_group_big.items():
        if not big:
            continue
        hier.setdefault(big, []).append(feat)
    return hier


# ---------- public API ----------
def extract_features(
    df: pd.DataFrame,
    experiment_level: str,
    fit_multiple_distributions: bool = False,
    n_components_range=None,
    *,
    window_size: int | str | None = "auto",
    time_unit: str = "s",
    add_repeat_suffix: bool = False,
):
    df_feature_all = _build_all_features(
        df,
        window_size=window_size,
        time_unit=time_unit,
        add_repeat_suffix=add_repeat_suffix,
    )

    def _is_selected_feature(col: str) -> bool:
        if col in (
            "inter_arrival_time_shape_tail",
            "inter_arrival_time_scale_median",
            "inter_arrival_time_scale_iqr",
            "resource_count",
        ):
            return True
        if col.startswith("processing_duration_") and (
            col.endswith("_shape_tail")
            or col.endswith("_scale_median")
            or col.endswith("_scale_iqr")
        ):
            return True
        return False

    keep_cols = [c for c in df_feature_all.columns if _is_selected_feature(c)]
    df_feature = df_feature_all[keep_cols].copy()

    feature_group_big = {c: _COLUMN_TO_GROUP.get(c) for c in df_feature.columns}
    feature_hierarchy = build_feature_hierarchy(feature_group_big)

    return df_feature, feature_hierarchy
