"""Bộ khung thực nghiệm dùng chung (Experiment Runner) cho cả 10 mô hình.

Kiến trúc này tuân thủ Mục 2.4 và 5.2 của tài liệu:
- Mỗi thuật toán nằm trong 1 file .py độc lập trong src/models/.
- Tất cả 10 file cùng gọi `run_experiment(...)` để đảm bảo:
  + Cùng bộ dữ liệu sau cleaning & feature engineering.
  + Cùng tỷ lệ chia Train/Validation và RANDOM_STATE = 42.
  + Preprocessing được fit duy nhất trong sklearn Pipeline trên tập train.
  + Tự động lưu metrics, predictions, model (.joblib) và biểu đồ phân tích lỗi.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from config import (
    TRAIN_PATH,
    TARGET_COLUMN,
    RANDOM_STATE,
    VALIDATION_SIZE,
    USE_PREP_TIME,
    RUN_CV,
    CV_FOLDS,
    OUTPUT_DIR,
    FIGURES_DIR,
    PREDICTIONS_DIR,
    METRICS_DIR,
    MODELS_DIR,
)
from src.data.load_data import load_train_data
from src.data.cleaning import clean_food_delivery_data
from src.features.feature_engineering import build_feature_dataframe
from src.preprocessing.preprocess import build_preprocessor
from src.evaluation.metrics import regression_metrics, plot_error_diagnostics


def slugify_model_name(model_name: str) -> str:
    return (
        model_name.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace(" ", "_")
    )


def prepare_train_validation_data(use_prep_time: bool = USE_PREP_TIME):
    """Đọc, làm sạch, trích xuất feature và chia Train/Validation cố định."""
    raw_df = load_train_data(TRAIN_PATH)
    cleaned_df = clean_food_delivery_data(raw_df, is_train=True)
    fe_df = build_feature_dataframe(cleaned_df, use_prep_time=use_prep_time)

    if TARGET_COLUMN not in fe_df.columns:
        raise ValueError(f"Không tìm thấy cột target '{TARGET_COLUMN}' sau khi làm sạch.")

    y = fe_df[TARGET_COLUMN].astype(float)
    X = fe_df.drop(columns=[TARGET_COLUMN])

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE
    )
    return X_train, X_valid, y_train, y_valid


def run_experiment(
    model_name: str,
    estimator,
    scale_numeric: bool = True,
    max_train_samples: int | None = None,
    run_cv: bool = RUN_CV,
):
    """Huấn luyện, đánh giá và lưu toàn bộ artifacts cho 1 mô hình hồi quy độc lập.

    Args:
        model_name: Tên hiển thị của mô hình (vd: 'Linear Regression').
        estimator: Đối tượng estimator sklearn/xgboost.
        scale_numeric: Bật StandardScaler cho đặc trưng số hay không.
        max_train_samples: Giới hạn số dòng train (hữu ích cho SVR để tránh treo máy).
        run_cv: Có chạy thêm 5-fold Cross-Validation trên tập train hay không.
    """
    print("=" * 68)
    print(f"ĐANG CHẠY MÔ HÌNH: {model_name}")
    print("=" * 68)

                                                   
    X_train, X_valid, y_train, y_valid = prepare_train_validation_data(use_prep_time=USE_PREP_TIME)

                                                          
    X_fit, y_fit = X_train, y_train
    if max_train_samples is not None and len(X_train) > max_train_samples:
        sample_idx = X_train.sample(n=max_train_samples, random_state=RANDOM_STATE).index
        X_fit, y_fit = X_train.loc[sample_idx], y_train.loc[sample_idx]
        print(f"[Lưu ý] {model_name} lấy mẫu {len(X_fit):,}/{len(X_train):,} dòng train để tối ưu thời gian chạy.")

                                                                               
    preprocessor = build_preprocessor(X_fit, scale_numeric=scale_numeric)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

                                                 
    cv_rmse_mean, cv_rmse_std = np.nan, np.nan
    if run_cv:
        kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_out = cross_validate(
            pipeline, X_fit, y_fit, cv=kf,
            scoring={"RMSE": "neg_root_mean_squared_error"},
            n_jobs=-1,
        )
        cv_rmse_mean = float(-cv_out["test_RMSE"].mean())
        cv_rmse_std = float(cv_out["test_RMSE"].std())
        print(f"  -> {CV_FOLDS}-Fold CV RMSE (Train): {cv_rmse_mean:.4f} ± {cv_rmse_std:.4f}")

                                          
    t0 = time.perf_counter()
    pipeline.fit(X_fit, y_fit)
    train_seconds = round(time.perf_counter() - t0, 3)

                                                                                         
    valid_preds = pipeline.predict(X_valid)
    train_preds = pipeline.predict(X_fit)

    valid_metrics = regression_metrics(y_valid, valid_preds)
    train_metrics = regression_metrics(y_fit, train_preds)

                                                             
    for d in (METRICS_DIR, PREDICTIONS_DIR, MODELS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    slug = slugify_model_name(model_name)

                                                                     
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
        "Train_Time_s": train_seconds,
        "Scale_Numeric": scale_numeric,
        "Train_Samples": len(X_fit),
    }
    if run_cv:
        row_dict["CV_RMSE_Mean"] = round(cv_rmse_mean, 4)
        row_dict["CV_RMSE_Std"] = round(cv_rmse_std, 4)

    new_row_df = pd.DataFrame([row_dict])
    if metrics_path.exists():
        old_df = pd.read_csv(metrics_path)
        old_df = old_df[old_df["Model"] != model_name]
        combined_df = pd.concat([old_df, new_row_df], ignore_index=True)
    else:
        combined_df = new_row_df

    combined_df = combined_df.sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    combined_df.to_csv(metrics_path, index=False)

                                                                      
    pred_df = X_valid.copy()
    pred_df["y_true"] = y_valid.to_numpy()
    pred_df["y_pred"] = valid_preds
    pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]
    pred_df["abs_error"] = np.abs(pred_df["residual"])
    pred_df.to_csv(PREDICTIONS_DIR / f"{slug}.csv", index=False)

                                       
    model_file = MODELS_DIR / f"{slug}.joblib"
    joblib.dump(pipeline, model_file)

                                                        
    fig_file = FIGURES_DIR / f"diagnostics_{slug}.png"
    plot_error_diagnostics(y_valid, valid_preds, model_name, fig_file)

                                                            
    meta = {
        "model_name": model_name,
        "estimator": repr(estimator),
        "scale_numeric": scale_numeric,
        "use_prep_time": USE_PREP_TIME,
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "n_train": int(len(X_fit)),
        "n_valid": int(len(X_valid)),
        "features": list(X_train.columns),
        "train_time_seconds": train_seconds,
        "validation_metrics": valid_metrics,
        "train_metrics": train_metrics,
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    (METRICS_DIR / f"{slug}_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

                                        
    print(f"Thời gian huấn luyện : {train_seconds:.3f} giây (Train={len(X_fit):,}, Valid={len(X_valid):,})")
    print(f"  MAE      : {valid_metrics['MAE']:.4f} phút")
    print(f"  MSE      : {valid_metrics['MSE']:.4f}")
    print(f"  RMSE     : {valid_metrics['RMSE']:.4f} phút  (Train RMSE: {train_metrics['RMSE']:.4f})")
    print(f"  R2       : {valid_metrics['R2']:.4f}       (Train R2  : {train_metrics['R2']:.4f})")
    print(f"  MAPE     : {valid_metrics['MAPE (%)']:.2f} %")
    print(f"  MedAE    : {valid_metrics['MedAE']:.4f} phút")
    print(f"Đã lưu kết quả vào: {OUTPUT_DIR}")
    return pipeline, valid_metrics
