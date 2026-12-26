"""Mô hình 04: ElasticNet (Kết hợp điều chuẩn L1 và L2).
Chạy từ thư mục gốc: python -m src.models.elastic_net
"""

from sklearn.linear_model import ElasticNet
from src.models.experiment import run_experiment


def main():
    estimator = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000)
    return run_experiment(
        model_name="ElasticNet",
        estimator=estimator,
        scale_numeric=True,
    )


if __name__ == "__main__":
    main()
