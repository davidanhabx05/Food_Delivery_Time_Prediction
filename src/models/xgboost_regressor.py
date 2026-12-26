"""Mô hình 10: XGBoost Regressor (Gradient-Boosted Decision Trees có điều chuẩn).
Chạy từ thư mục gốc: python -m src.models.xgboost_regressor
"""

from xgboost import XGBRegressor
from config import RANDOM_STATE
from src.models.experiment import run_experiment


def main():
    estimator = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return run_experiment(
        model_name="XGBoost",
        estimator=estimator,
        scale_numeric=False,
    )


if __name__ == "__main__":
    main()
