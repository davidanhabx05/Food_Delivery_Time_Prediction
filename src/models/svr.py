"""Mô hình 06: Support Vector Regression (SVR - Kernel RBF).
Chạy từ thư mục gốc: python -m src.models.svr

Lưu ý: Kernel RBF có độ phức tạp O(n^2 ~ n^3), vì vậy sử dụng SVR_MAX_TRAIN
từ config.py để chạy ổn định trên laptop 16GB RAM (có thể đặt None để chạy full).
"""

from sklearn.svm import SVR
from config import SVR_MAX_TRAIN
from src.models.experiment import run_experiment


def main():
    estimator = SVR(kernel="rbf", C=10.0, epsilon=0.5, cache_size=1000)
    return run_experiment(
        model_name="SVR",
        estimator=estimator,
        scale_numeric=True,
        max_train_samples=SVR_MAX_TRAIN,
    )


if __name__ == "__main__":
    main()
