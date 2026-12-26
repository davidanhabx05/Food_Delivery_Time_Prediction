"""Mô hình 02: Ridge Regression (Hồi quy tuyến tính với điều chuẩn L2).
Chạy từ thư mục gốc: python -m src.models.ridge_regression
"""

from sklearn.linear_model import Ridge
from src.models.experiment import run_experiment


def main():
    estimator = Ridge(alpha=1.0)
    return run_experiment(
        model_name="Ridge Regression",
        estimator=estimator,
        scale_numeric=True,
    )


if __name__ == "__main__":
    main()
