"""Mô hình 03: Lasso Regression (Hồi quy tuyến tính với điều chuẩn L1).
Chạy từ thư mục gốc: python -m src.models.lasso_regression
"""

from sklearn.linear_model import Lasso
from src.models.experiment import run_experiment


def main():
    estimator = Lasso(alpha=0.01, max_iter=20000)
    return run_experiment(
        model_name="Lasso Regression",
        estimator=estimator,
        scale_numeric=True,
    )


if __name__ == "__main__":
    main()
