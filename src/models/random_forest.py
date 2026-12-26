"""Mô hình 08: Random Forest Regressor (Ensemble Bagging nhiều cây quyết định).
Chạy từ thư mục gốc: python -m src.models.random_forest
"""

from sklearn.ensemble import RandomForestRegressor
from config import RANDOM_STATE
from src.models.experiment import run_experiment


def main():
    estimator = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        max_features=0.5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return run_experiment(
        model_name="Random Forest",
        estimator=estimator,
        scale_numeric=False,
    )


if __name__ == "__main__":
    main()
