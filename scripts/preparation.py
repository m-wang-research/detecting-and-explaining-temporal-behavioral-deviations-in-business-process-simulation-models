#!/usr/bin/env python3

from typing import Dict, Tuple

import pandas as pd


def _standardize_event_log_columns(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {
        "task": "activity",
        "Activity": "activity",
        "Start_Time": "start_time",
        "End_Time": "end_time",
        "completion_time": "end_time",
        "Resource": "resource",
        "case:concept:name": "case_id",
        "concept:name": "activity",
        "time:start": "start_time",
        "time:timestamp": "end_time",
        "org:resource": "resource",
    }
    df = df.rename(columns={k: v for k, v in colmap.items() if k in df.columns}).copy()
    required_cols = ["case_id", "activity", "start_time", "end_time", "resource"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Event log is missing required columns after normalization. "
            f"Missing: {missing_cols}. Available: {list(df.columns)}"
        )
    df = df[required_cols].copy()
    if "start_time" in df.columns:
        df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    if "end_time" in df.columns:
        df["end_time"] = pd.to_datetime(df["end_time"], utc=True, errors="coerce")

    if {"case_id", "start_time", "end_time"}.issubset(df.columns):
        bad_cases = df.loc[
            df["start_time"].isna() | df["end_time"].isna(), "case_id"
        ].unique()
        if len(bad_cases) > 0:
            df = df[~df["case_id"].isin(bad_cases)].reset_index(drop=True)
    return df


def _split_log_by_case_start_time(
    df_std: pd.DataFrame,
    train_ratio: float = 0.7,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    g = (
        df_std.groupby("case_id")["start_time"]
        .min()
        .sort_values()
        .reset_index()
        .rename(columns={"start_time": "case_start"})
    )

    if g.empty:
        return df_std.copy(), df_std.iloc[0:0].copy()

    k = max(1, int(len(g) * train_ratio))
    k = min(k, len(g) - 1)
    cut_ts = g.loc[k - 1, "case_start"]

    train_cases = g.loc[g["case_start"] <= cut_ts, "case_id"]
    test_cases = g.loc[g["case_start"] > cut_ts, "case_id"]

    df_train = df_std[df_std["case_id"].isin(train_cases)].copy()
    df_test = df_std[df_std["case_id"].isin(test_cases)].copy()
    return df_train, df_test


def _truncate_to_min_case_count(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def _ordered_cases(df: pd.DataFrame) -> pd.Index:
        if "start_time" in df.columns:
            return df.groupby("case_id")["start_time"].min().sort_values().index
        return df["case_id"].drop_duplicates()

    cases_a = _ordered_cases(df_a)
    cases_b = _ordered_cases(df_b)
    n_a, n_b = len(cases_a), len(cases_b)

    if n_a == 0 or n_b == 0:
        return df_a.copy(), df_b.copy()

    n = min(n_a, n_b)

    keep_a = set(cases_a[:n])
    keep_b = set(cases_b[:n])

    df_a_trunc = df_a[df_a["case_id"].isin(keep_a)].copy()
    df_b_trunc = df_b[df_b["case_id"].isin(keep_b)].copy()

    return df_a_trunc, df_b_trunc


def prepare_logs_with_time_split(
    data_paths: Dict[str, Dict[str, object]],
    train_ratio: float = 0.7,
) -> Dict[str, pd.DataFrame]:
    if "ground_truth" not in data_paths or "simulation" not in data_paths:
        raise ValueError(
            "prepare_logs_with_time_split expects 'ground_truth' and 'simulation' keys in data_paths."
        )

    gt_path = data_paths["ground_truth"]["path"]
    sim_path = data_paths["simulation"]["path"]

    gt_raw = pd.read_csv(gt_path)
    sim_raw = pd.read_csv(sim_path)

    gt_df = _standardize_event_log_columns(gt_raw)
    sim_df = _standardize_event_log_columns(sim_raw)

    gt_train_log, gt_test_log = _split_log_by_case_start_time(
        gt_df, train_ratio=train_ratio
    )
    sim_train_log, sim_test_log = _split_log_by_case_start_time(
        sim_df, train_ratio=train_ratio
    )

    gt_train_log, sim_train_log = _truncate_to_min_case_count(
        gt_train_log, sim_train_log
    )
    gt_test_log, sim_test_log = _truncate_to_min_case_count(gt_test_log, sim_test_log)

    return {
        "ground_truth_train": gt_train_log,
        "ground_truth_test": gt_test_log,
        "simulation_train": sim_train_log,
        "simulation_test": sim_test_log,
    }
