"""Mô hình 01: Linear Regression (Hồi quy tuyến tính cơ sở - Baseline).
Chạy từ thư mục gốc: python -m src.models.linear_regression
"""

from sklearn.linear_model import LinearRegression
from src.models.experiment import run_experiment


def main():
    estimator = LinearRegression()
    return run_experiment(
        model_name="Linear Regression",
        estimator=estimator,
        scale_numeric=True,
    )


if __name__ == "__main__":
    main()
