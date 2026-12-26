"""Mô hình 05: K-Nearest Neighbors Regressor (Dự báo theo K láng giềng gần nhất).
Chạy từ thư mục gốc: python -m src.models.knn_regressor
"""

from sklearn.neighbors import KNeighborsRegressor
from src.models.experiment import run_experiment


def main():
    estimator = KNeighborsRegressor(
        n_neighbors=10,
        weights="distance",
        n_jobs=-1,
    )
    return run_experiment(
        model_name="KNN Regressor",
        estimator=estimator,
        scale_numeric=True,
    )


if __name__ == "__main__":
    main()
