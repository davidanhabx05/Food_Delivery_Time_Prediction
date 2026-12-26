"""Bước tối ưu siêu tham số (Hyperparameter Tuning) cho mô hình tốt nhất.

Tuân thủ Mục 5.6 của tài liệu:
- CHỈ thực hiện RandomizedSearchCV bằng Cross-Validation trên tập TRAIN (X_train, y_train).
- Tập Validation (X_valid, y_valid) tuyệt đối không tham gia chọn tham số, chỉ dùng đánh giá 1 lần cuối cùng.

Chạy từ thư mục gốc:
    python -m src.models.tune_best_model
    python -m src.models.tune_best_model --model random_forest --n-iter 12
    python -m src.models.tune_best_model --model xgboost --n-iter 15
"""

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from config import (
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    RANDOM_STATE,
    USE_PREP_TIME,
)
from src.evaluation.metrics import plot_error_diagnostics, regression_metrics
from src.models.experiment import prepare_train_validation_data, slugify_model_name
from src.preprocessing.preprocess import build_preprocessor


def get_search_space(model_key: str):
    """Trả về (display_name, estimator, param_distributions, scale_numeric)."""
    if model_key == "random_forest":
        est = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        params = {
            "model__n_estimators": randint(150, 350),
            "model__max_depth": [12, 16, 20, None],
            "model__min_samples_leaf": randint(1, 6),
            "model__max_features": [0.4, 0.5, 0.7, "sqrt"],
        }
        return "Random Forest (Tuned)", est, params, False

    if model_key == "gradient_boosting":
        est = GradientBoostingRegressor(random_state=RANDOM_STATE)
        params = {
            "model__n_estimators": randint(150, 350),
            "model__learning_rate": uniform(0.03, 0.12),
            "model__max_depth": randint(3, 8),
            "model__subsample": uniform(0.7, 0.3),
            "model__min_samples_leaf": randint(5, 25),
        }
        return "Gradient Boosting (Tuned)", est, params, False

    if model_key == "xgboost":
        from xgboost import XGBRegressor
        est = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        params = {
            "model__n_estimators": randint(250, 700),
            "model__learning_rate": uniform(0.02, 0.08),
            "model__max_depth": randint(4, 10),
            "model__min_child_weight": randint(1, 8),
            "model__subsample": uniform(0.7, 0.3),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_alpha": uniform(0.0, 0.5),
            "model__reg_lambda": uniform(0.5, 2.0),
        }
        return "XGBoost (Tuned)", est, params, False

    raise ValueError(f"Chưa hỗ trợ tuning cho '{model_key}'. Chọn: random_forest | xgboost | gradient_boosting")


def detect_best_tunable_model() -> str:
    """Tự động chọn mô hình mạnh nhất trong nhóm cây/boosting từ model_comparison.csv."""
    metrics_path = METRICS_DIR / "model_comparison.csv"
    if metrics_path.exists():
        df = pd.read_csv(metrics_path).sort_values(by="RMSE", ascending=True)
        for name in df["Model"]:
            low = str(name).lower()
            if "xgboost" in low:
                return "xgboost"
            if "random forest" in low:
                return "random_forest"
            if "gradient boosting" in low:
                return "gradient_boosting"
    return "random_forest"


def tune_model(model_key: str | None = None, n_iter: int = 10, cv_folds: int = CV_FOLDS):
    if model_key is None:
        model_key = detect_best_tunable_model()

    model_name, estimator, param_dist, scale_numeric = get_search_space(model_key)
    print("=" * 68)
    print(f"TINH CHỈNH SIÊU THAM SỐ (RandomizedSearchCV): {model_name}")
    print(f"Số tổ hợp thử nghiệm: {n_iter} | Số fold CV: {cv_folds}")
    print("=" * 68)

    X_train, X_valid, y_train, y_valid = prepare_train_validation_data(use_prep_time=USE_PREP_TIME)
    preprocessor = build_preprocessor(X_train, scale_numeric=scale_numeric)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=kf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    tune_seconds = round(time.perf_counter() - t0, 3)

    best_pipe = search.best_estimator_
    best_cv_rmse = float(-search.best_score_)

    valid_preds = best_pipe.predict(X_valid)
    train_preds = best_pipe.predict(X_train)
    valid_metrics = regression_metrics(y_valid, valid_preds)
    train_metrics = regression_metrics(y_train, train_preds)

                   
    for d in (METRICS_DIR, PREDICTIONS_DIR, MODELS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    slug = slugify_model_name(model_name)
    joblib.dump(best_pipe, MODELS_DIR / f"{slug}.joblib")
    plot_error_diagnostics(y_valid, valid_preds, model_name, FIGURES_DIR / f"diagnostics_{slug}.png")

    pred_df = X_valid.copy()
    pred_df["y_true"] = y_valid.to_numpy()
    pred_df["y_pred"] = valid_preds
    pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]
    pred_df["abs_error"] = np.abs(pred_df["residual"])
    pred_df.to_csv(PREDICTIONS_DIR / f"{slug}.csv", index=False)

                                        
    metrics_path = METRICS_DIR / "model_comparison.csv"
    row_dict = {
        "Model": model_name,
        "MAE": round(valid_metrics["MAE"], 4),
        "MSE": round(valid_metrics["MSE"], 4),
        "RMSE": round(valid_metrics["RMSE"], 4),
        "R2": round(valid_metrics["R2"], 4),
        "MAPE (%)": round(valid_metrics["MAPE (%)"], 2),
        "MedAE": round(valid_metrics["MedAE"], 4),
        "Train_RMSE": round(train_metrics["RMSE"], 4),
        "Train_R2": round(train_metrics["R2"], 4),
        "Train_Time_s": tune_seconds,
        "Scale_Numeric": scale_numeric,
        "Train_Samples": len(X_train),
    }
    new_row = pd.DataFrame([row_dict])
    if metrics_path.exists():
        old_df = pd.read_csv(metrics_path)
        old_df = old_df[old_df["Model"] != model_name]
        combined = pd.concat([old_df, new_row], ignore_index=True)
    else:
        combined = new_row
    combined = combined.sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    combined.to_csv(metrics_path, index=False)

                                                
    meta = {
        "model_name": model_name,
        "best_params": {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
                        for k, v in search.best_params_.items()},
        "best_cv_rmse": round(best_cv_rmse, 4),
        "validation_metrics": valid_metrics,
        "train_metrics": train_metrics,
        "tune_time_seconds": tune_seconds,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    (METRICS_DIR / f"{slug}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nHoàn tất tuning sau {tune_seconds:.1f}s!")
    print("Siêu tham số tối ưu:", meta["best_params"])
    print(f"  Best {cv_folds}-Fold CV RMSE : {best_cv_rmse:.4f} phút")
    print(f"  Validation MAE     : {valid_metrics['MAE']:.4f} phút")
    print(f"  Validation RMSE    : {valid_metrics['RMSE']:.4f} phút")
    print(f"  Validation R2      : {valid_metrics['R2']:.4f}")
    print(f"  Validation MAPE    : {valid_metrics['MAPE (%)']:.2f} %")
    return best_pipe, valid_metrics


def main():
    parser = argparse.ArgumentParser(description="Tune top regression model using RandomizedSearchCV")
    parser.add_argument("--model", type=str, default=None, choices=["random_forest", "xgboost", "gradient_boosting"])
    parser.add_argument("--n-iter", type=int, default=10)
    parser.add_argument("--cv", type=int, default=CV_FOLDS)
    args = parser.parse_args()
    tune_model(model_key=args.model, n_iter=args.n_iter, cv_folds=args.cv)


if __name__ == "__main__":
    main()
