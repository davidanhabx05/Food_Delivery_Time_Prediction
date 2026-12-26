"""Mô hình 09: Gradient Boosting Regressor (Ensemble Boosting tuần tự).
Chạy từ thư mục gốc: python -m src.models.gradient_boosting
"""

from sklearn.ensemble import GradientBoostingRegressor
from config import RANDOM_STATE
from src.models.experiment import run_experiment


def main():
    estimator = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        subsample=0.8,
        random_state=RANDOM_STATE,
    )
    return run_experiment(
        model_name="Gradient Boosting",
        estimator=estimator,
        scale_numeric=False,
    )


if __name__ == "__main__":
    main()
