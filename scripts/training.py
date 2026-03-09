#!/usr/bin/env python3

import os
import json
import shap
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    f1_score,
)
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="shap")


@dataclass(frozen=True)
class TrainingConfig:
    scoring: str = "roc_auc"
    shap_topk: int = 30
    save_shap_json: bool = True
    return_shap_payload: bool = False
    n_jobs: int = 1
    catboost_iterations: int = 120
    catboost_depth: int = 3
    random_seed: int = 0
    setting_group_tag: Optional[str] = None
    feature_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = None


@dataclass(frozen=True)
class TrainingResult:
    payload: Dict[str, Any]


def build_preprocessor(df_X: pd.DataFrame):
    df_X = df_X.copy()
    cat_cols = df_X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    num_cols = df_X.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        try:
            if pd.api.types.is_integer_dtype(
                df_X[c].dtype
            ) or pd.api.types.is_float_dtype(df_X[c].dtype):
                df_X[c] = df_X[c].astype("float64")
        except Exception as exc:
            warnings.warn(
                f"Failed to cast numeric column '{c}' to float64: {exc}",
                RuntimeWarning,
            )
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[("cat", ohe, cat_cols), ("num", "passthrough", num_cols)]
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def align_train_test_columns(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    label_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_train = df_train.copy()
    df_test = df_test.copy()
    train_features = set(df_train.columns) - {label_col}
    test_features = set(df_test.columns) - {label_col}
    common_features = train_features & test_features
    if not common_features:
        raise ValueError("No common feature columns between train and test.")
    common_features_ordered = [
        c for c in df_train.columns if c != label_col and c in common_features
    ]
    df_train = df_train[[label_col] + common_features_ordered].copy()
    df_test = df_test[[label_col] + common_features_ordered].copy()
    return df_train, df_test


def get_candidate_models(
    *,
    catboost_iterations: int = 120,
    catboost_depth: int = 4,
    random_seed: int = 0,
):
    return {
        "CatBoost": (
            CatBoostClassifier(
                verbose=0,
                random_state=int(random_seed),
                allow_writing_files=False,
            ),
            {
                "clf__iterations": [int(catboost_iterations)],
                "clf__depth": [int(catboost_depth)],
            },
        ),
    }


def _train_impl(
    base_path: str,
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    scoring: str = "roc_auc",
    shap_topk: int = 30,
    save_shap_json: bool = True,
    return_shap_payload: bool = False,
    n_jobs: int = 1,
    catboost_iterations: int = 120,
    catboost_depth: int = 3,
    random_seed: int = 0,
    setting_group_tag: Optional[str] = None,
    feature_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = None,
) -> Dict[str, Any]:
    from datetime import datetime

    fig_dir = os.path.join(base_path, "figures")
    shap_dir = os.path.join(
        fig_dir, "shap", setting_group_tag if setting_group_tag else ""
    )

    if "label" not in df_train.columns:
        raise ValueError("df_train must contain 'label'.")

    if df_test is not None and not df_test.empty:
        if "label" not in df_test.columns:
            raise ValueError("df_test must contain 'label'.")
        df_train, df_test = align_train_test_columns(
            df_train, df_test, label_col="label"
        )

    X_train = df_train.drop(columns=["label"])
    y_train = df_train["label"].astype(int)

    preprocessor = build_preprocessor(X_train)
    clf = CatBoostClassifier(
        iterations=int(catboost_iterations),
        depth=int(catboost_depth),
        verbose=0,
        random_state=int(random_seed),
        allow_writing_files=False,
    )
    best_name = "CatBoost"
    best_pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    best_pipe.fit(X_train, y_train)
    oof_proba = best_pipe.predict_proba(X_train)[:, 1]
    if y_train.nunique() >= 2:
        fpr, tpr, thresholds = roc_curve(y_train.values, oof_proba)
        idx = np.argmax(tpr - fpr)
        best_thr = float(thresholds[idx])
    else:
        best_thr = 0.5

    ts = datetime.now().strftime("%Y%m%d_%H%M")

    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]

    X_enc_train = prep.transform(X_train)
    if hasattr(X_enc_train, "toarray"):
        X_enc_train = X_enc_train.toarray()
    elif isinstance(X_enc_train, pd.DataFrame):
        X_enc_train = X_enc_train.replace({pd.NA: np.nan}).astype("float64").values
    else:
        X_enc_train = np.asarray(X_enc_train, dtype="float64")
    X_enc_train = np.nan_to_num(X_enc_train, nan=0.0, posinf=0.0, neginf=0.0)

    feat_names = (
        prep.get_feature_names_out()
        if hasattr(prep, "get_feature_names_out")
        else np.array([f"f{i}" for i in range(X_enc_train.shape[1])])
    )

    shap_json_path_train = ""
    explainer = None
    test_shap_payload: Dict[str, Any] = {}

    if save_shap_json or return_shap_payload:
        try:
            explainer = shap.TreeExplainer(clf)
            shap_values_train = explainer.shap_values(X_enc_train)
            shap_vals_train = (
                np.array(shap_values_train[list(clf.classes_).index(1)])
                if isinstance(shap_values_train, list)
                else np.array(shap_values_train)
            )
            if shap_vals_train.ndim == 3:
                shap_vals_train = shap_vals_train.sum(axis=2)
            mean_abs_shap_train = np.mean(np.abs(shap_vals_train), axis=0).astype(float)
            mean_signed_shap_train = np.mean(shap_vals_train, axis=0).astype(float)
            order_train = np.argsort(mean_abs_shap_train)[::-1]
            topk_idx_train = order_train[: min(shap_topk, len(order_train))]
            shap_json_payload_train = {
                "shap_values": np.array(shap_vals_train).tolist(),
                "feature_names": [str(f) for f in feat_names],
                "mean_abs_shap": [float(x) for x in mean_abs_shap_train],
                "mean_signed_shap": [float(x) for x in mean_signed_shap_train],
                "topk_indices": [int(i) for i in topk_idx_train],
            }
            if save_shap_json:
                os.makedirs(shap_dir, exist_ok=True)
                shap_json_path_train = os.path.join(shap_dir, f"shap_values_{ts}.json")
                with open(shap_json_path_train, "w") as f:
                    json.dump(shap_json_payload_train, f)
        except Exception as exc:
            raise RuntimeError(
                "Failed to compute training SHAP values. "
                "Check model compatibility and input feature matrix."
            ) from exc

    train_auc = roc_auc_score(y_train, oof_proba)
    oof_pred = (oof_proba >= best_thr).astype(int)
    tn_oof, fp_oof, fn_oof, tp_oof = confusion_matrix(
        y_train, oof_pred, labels=[0, 1]
    ).ravel()
    train_weighted_f1 = f1_score(y_train, oof_pred, average="weighted")
    cls_report_train = classification_report(
        y_train, oof_pred, labels=[0, 1], target_names=["Real", "Sim"], output_dict=True
    )
    train_proba_in_sample = best_pipe.predict_proba(X_train)[:, 1]
    train_auc_in_sample = roc_auc_score(y_train, train_proba_in_sample)

    tests_result: Dict[str, Any] = {}
    if df_test is not None and not df_test.empty:
        X_test = df_test.drop(columns=["label"])
        y_test = df_test["label"].astype(int)

        test_proba = best_pipe.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= best_thr).astype(int)

        try:
            test_auc = roc_auc_score(y_test, test_proba)
        except ValueError:
            test_auc = float("nan")

        tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
        test_weighted_f1 = f1_score(y_test, test_pred, average="weighted")
        cls_report_test = classification_report(
            y_test,
            test_pred,
            labels=[0, 1],
            target_names=["Real", "Sim"],
            output_dict=True,
        )

        tests_result["test"] = {
            "size": int(len(X_test)),
            "test_auc": float(test_auc),
            "test_confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "test_weighted_f1": float(test_weighted_f1),
            "classification_report": cls_report_test,
            "test_proba": [float(x) for x in test_proba],
            "test_pred": [int(x) for x in test_pred],
        }

        shap_json_path_test = ""
        if (save_shap_json or return_shap_payload) and explainer is not None:
            try:
                X_enc_test = prep.transform(X_test)
                if hasattr(X_enc_test, "toarray"):
                    X_enc_test = X_enc_test.toarray()
                elif isinstance(X_enc_test, pd.DataFrame):
                    X_enc_test = (
                        X_enc_test.replace({pd.NA: np.nan}).astype("float64").values
                    )
                else:
                    X_enc_test = np.asarray(X_enc_test, dtype="float64")
                X_enc_test = np.nan_to_num(X_enc_test, nan=0.0, posinf=0.0, neginf=0.0)

                shap_values_test = explainer.shap_values(X_enc_test)
                shap_vals_test = (
                    np.array(shap_values_test[list(clf.classes_).index(1)])
                    if isinstance(shap_values_test, list)
                    else np.array(shap_values_test)
                )
                if shap_vals_test.ndim == 3:
                    shap_vals_test = shap_vals_test.sum(axis=2)

                mean_abs_shap_test = np.mean(np.abs(shap_vals_test), axis=0).astype(
                    float
                )
                mean_signed_shap_test = np.mean(shap_vals_test, axis=0).astype(float)
                order_test = np.argsort(mean_abs_shap_test)[::-1]
                topk_idx_test = order_test[: min(shap_topk, len(order_test))]
                shap_json_payload_test = {
                    "shap_values": np.array(shap_vals_test).tolist(),
                    "feature_names": [str(f) for f in feat_names],
                    "mean_abs_shap": [float(x) for x in mean_abs_shap_test],
                    "mean_signed_shap": [float(x) for x in mean_signed_shap_test],
                    "topk_indices": [int(i) for i in topk_idx_test],
                }
                if save_shap_json:
                    os.makedirs(shap_dir, exist_ok=True)
                    shap_json_path_test = os.path.join(
                        shap_dir, f"shap_values_test_{ts}.json"
                    )
                    with open(shap_json_path_test, "w") as f:
                        json.dump(shap_json_payload_test, f)
                    tests_result["test"]["test_shap"] = {
                        "shap_json_path_test": shap_json_path_test
                    }
                if return_shap_payload:
                    test_shap_payload = shap_json_payload_test
            except Exception as exc:
                raise RuntimeError(
                    "Failed to compute test SHAP values. "
                    "Check test feature alignment with the trained model."
                ) from exc

    result = {
        "training": {
            "size": int(len(X_train)),
            "best_model_name": best_name if best_name is not None else "",
            "best_threshold": float(best_thr) if best_thr is not None else None,
            "scoring": scoring if scoring is not None else "",
            "train_auc": float(train_auc),
            "train_confusion_matrix": {
                "tn": int(tn_oof),
                "fp": int(fp_oof),
                "fn": int(fn_oof),
                "tp": int(tp_oof),
            },
            "train_weighted_f1": float(train_weighted_f1),
            "classification_report": cls_report_train,
            "train_proba": [float(x) for x in oof_proba],
            "train_pred": [int(x) for x in oof_pred],
            "train_auc_in_sample": float(train_auc_in_sample),
            "features": [{"name": str(f)} for f in feat_names],
            "train_shap": {"shap_json_path_train": shap_json_path_train},
        },
        "tests": tests_result,
        "info": {"feature_hierarchy": feature_hierarchy or {}},
    }
    if return_shap_payload and test_shap_payload:
        result["tests"].setdefault("test", {})["test_shap_payload"] = test_shap_payload
    return result


class ModelTrainer:
    def __init__(self, config: TrainingConfig):
        self.config = config

    def run(
        self,
        *,
        base_path: str,
        df_train: pd.DataFrame,
        df_test: Optional[pd.DataFrame] = None,
    ) -> TrainingResult:
        payload = _train_impl(
            base_path=base_path,
            df_train=df_train,
            df_test=df_test,
            scoring=self.config.scoring,
            shap_topk=self.config.shap_topk,
            save_shap_json=self.config.save_shap_json,
            return_shap_payload=self.config.return_shap_payload,
            n_jobs=self.config.n_jobs,
            catboost_iterations=self.config.catboost_iterations,
            catboost_depth=self.config.catboost_depth,
            random_seed=self.config.random_seed,
            setting_group_tag=self.config.setting_group_tag,
            feature_hierarchy=self.config.feature_hierarchy,
        )
        return TrainingResult(payload=payload)


def train(
    base_path: str,
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame] = None,
    scoring: str = "roc_auc",
    shap_topk: int = 30,
    save_shap_json: bool = True,
    return_shap_payload: bool = False,
    n_jobs: int = 1,
    catboost_iterations: int = 120,
    catboost_depth: int = 3,
    random_seed: int = 0,
    setting_group_tag: Optional[str] = None,
    feature_hierarchy: Optional[Dict[str, Dict[str, List[str]]]] = None,
) -> Dict[str, Any]:
    trainer = ModelTrainer(
        TrainingConfig(
            scoring=scoring,
            shap_topk=shap_topk,
            save_shap_json=save_shap_json,
            return_shap_payload=return_shap_payload,
            n_jobs=n_jobs,
            catboost_iterations=catboost_iterations,
            catboost_depth=catboost_depth,
            random_seed=random_seed,
            setting_group_tag=setting_group_tag,
            feature_hierarchy=feature_hierarchy,
        )
    )
    return trainer.run(
        base_path=base_path,
        df_train=df_train,
        df_test=df_test,
    ).payload


if __name__ == "__main__":
    print("This script is intended to be imported and used via the `train` function.")
