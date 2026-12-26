"""Module đọc dữ liệu gốc từ data/raw/ và kiểm tra schema cơ bản."""

from pathlib import Path
import pandas as pd
from config import TRAIN_PATH, TEST_PATH


def load_train_data(path: Path | str = TRAIN_PATH) -> pd.DataFrame:
    """Đọc file train.csv nguyên bản (không chỉnh sửa file gốc)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file train tại: {path}\n"
            "Hãy tải bộ Food Delivery Dataset từ Kaggle và đặt train.csv vào thư mục data/raw/."
        )
    return pd.read_csv(path)


def load_test_data(path: Path | str = TEST_PATH) -> pd.DataFrame:
    """Đọc file test.csv nguyên bản phục vụ inference cuối cùng."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file test tại: {path}\n"
            "Hãy đặt test.csv vào thư mục data/raw/."
        )
    return pd.read_csv(path)


def audit_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Khảo sát nhanh schema: kiểu dữ liệu, NaN thật và NaN ẩn dưới dạng chuỗi 'NaN '."""
    rows = []
    for col in df.columns:
        series = df[col]
        is_text = pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
        real_na = int(series.isna().sum())
        str_na = int(series.astype(str).str.strip().str.contains(r"(?i)\bnan\b", regex=True).sum()) if is_text else 0
        sample = series.dropna().iloc[0] if series.notna().any() else None
        rows.append({
            "column": col,
            "dtype": str(series.dtype),
            "real_na": real_na,
            "string_na": str_na,
            "n_unique": int(series.nunique(dropna=True)),
            "sample_value": repr(sample),
        })
    return pd.DataFrame(rows)
