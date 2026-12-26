"""Mô hình 07: Decision Tree Regressor (Cây quyết định hồi quy).
Chạy từ thư mục gốc: python -m src.models.decision_tree
"""

from sklearn.tree import DecisionTreeRegressor
from config import RANDOM_STATE
from src.models.experiment import run_experiment


def main():
    estimator = DecisionTreeRegressor(
        max_depth=10,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )
    return run_experiment(
        model_name="Decision Tree",
        estimator=estimator,
        scale_numeric=False,
    )


if __name__ == "__main__":
    main()
