"""Module xây dựng ColumnTransformer tiền xử lý (Imputation, Encoding, Scaling).

ColumnTransformer luôn được đặt bên trong sklearn Pipeline cùng với estimator:
- Khi gọi pipeline.fit(X_train, y_train): mọi thống kê (median, mean, std, danh mục)
  CHỈ được học từ tập huấn luyện X_train.
- Khi gọi pipeline.predict(X_valid): chỉ áp dụng transform, KHÔNG fit lại -> không rò rỉ dữ liệu.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    """Tạo bộ tiền xử lý phân tách rõ đặc trưng số và đặc trưng phân loại.

    Args:
        X: DataFrame chứa các đặc trưng đầu vào (X_train).
        scale_numeric: True cho Linear/Ridge/Lasso/ElasticNet/KNN/SVR;
                       False cho các mô hình cây (Decision Tree, Random Forest, GBM, XGBoost).
    """
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in X.columns if c not in numeric_columns]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop")
