"""Module làm sạch dữ liệu theo từng dòng (row-wise deterministic rules).

LƯU Ý CHỐNG DATA LEAKAGE:
- Toàn bộ hàm trong file này chỉ áp dụng quy tắc cố định trên từng dòng
  (strip khoảng trắng, đổi 'NaN' thành np.nan, tách số từ '(min) 24', sửa tọa độ lỗi...).
- KHÔNG tính trung bình/trung vị/mode toàn cục ở đây! Việc điền khuyết (imputation)
  được thực hiện trong sklearn Pipeline sau khi đã chia Train/Validation.
"""

import re
import numpy as np
import pandas as pd

from config import (
    TARGET_COLUMN,
    TARGET_COLUMN_CANDIDATES,
    COORDINATE_COLUMNS,
    NUMERIC_RAW_COLUMNS,
)


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Cắt khoảng trắng tên cột và chuẩn hóa tên cột target/weather giữa các bản Kaggle."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    rename_map = {}
    for col in df.columns:
        key = re.sub(r"[^a-z]", "", col.lower())
        if col in TARGET_COLUMN_CANDIDATES or key.startswith("timetaken"):
            rename_map[col] = TARGET_COLUMN
        elif key.startswith("weather"):
            rename_map[col] = "Weatherconditions"
    return df.rename(columns=rename_map)


def strip_text_values(df: pd.DataFrame) -> pd.DataFrame:
    """Cắt khoảng trắng thừa và chuyển các chuỗi 'NaN', 'nan', 'None', '' thành np.nan thật."""
    df = df.copy()
    missing_tokens = {"NaN", "nan", "NAN", "None", "null", ""}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(
            lambda v: np.nan if (isinstance(v, str) and v.strip() in missing_tokens)
            else (v.strip() if isinstance(v, str) else v)
        )
    return df


def time_to_minutes(value) -> float:
    """Đổi giờ dạng '11:30:00' hoặc phân số ngày (0.4791667) thành tổng số phút trong ngày."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if ":" in s:
        try:
            parts = s.split(":")
            hour = int(float(parts[0])) % 24
            minute = int(float(parts[1]))
            if 0 <= minute < 60:
                return float(hour * 60 + minute)
            return np.nan
        except (ValueError, IndexError):
            return np.nan
    try:
        v = float(s)
    except ValueError:
        return np.nan
                                                                                
    return float(round(v * 1440)) if 0.0 <= v < 1.0 else np.nan


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch cơ bản an toàn (giữ tương thích ngược với unit test của template)."""
    df = standardize_column_names(df)
    df = strip_text_values(df)
    return df


def clean_food_delivery_data(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Quy trình làm sạch đầy đủ cho bộ Food Delivery Dataset (Kaggle).

    Args:
        df: DataFrame đọc từ train.csv hoặc test.csv.
        is_train: True nếu là tập train (bỏ dòng thiếu target và dòng trùng lặp).
                  False nếu là tập test (giữ nguyên số dòng để xuất file dự đoán).
    """
    df = basic_cleaning(df)

                                                                                            
    if "Weatherconditions" in df.columns:
        df["Weatherconditions"] = (
            df["Weatherconditions"]
            .astype("object")
            .map(lambda v: v.replace("conditions", "").strip() if isinstance(v, str) else v)
            .replace({"NaN": np.nan, "": np.nan})
        )

                                                
    if TARGET_COLUMN in df.columns:
        extracted = df[TARGET_COLUMN].astype(str).str.extract(r"(\d+\.?\d*)")[0]
        df[TARGET_COLUMN] = pd.to_numeric(extracted, errors="coerce")

                                                               
    for col in NUMERIC_RAW_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

                                                         
    if "Delivery_person_Ratings" in df.columns:
                                                                       
        df.loc[(df["Delivery_person_Ratings"] > 5.0) | (df["Delivery_person_Ratings"] < 1.0),
               "Delivery_person_Ratings"] = np.nan

    if "Delivery_person_Age" in df.columns:
                                                  
        df.loc[(df["Delivery_person_Age"] < 18) | (df["Delivery_person_Age"] > 80),
               "Delivery_person_Age"] = np.nan

                                                                 
                                                               
                                                                            
    for col in COORDINATE_COLUMNS:
        if col in df.columns:
            df[col] = df[col].abs()
            df.loc[df[col] < 1.0, col] = np.nan

                                                 
    if "Order_Date" in df.columns:
        df["Order_Date"] = pd.to_datetime(df["Order_Date"], dayfirst=True, errors="coerce", format="mixed")

    if "Time_Orderd" in df.columns:
        df["order_minutes"] = df["Time_Orderd"].map(time_to_minutes)

    if "Time_Order_picked" in df.columns:
        df["picked_minutes"] = df["Time_Order_picked"].map(time_to_minutes)

                                              
    if "City" in df.columns:
        df["City"] = df["City"].replace({"Metropolitian": "Metropolitan"})

                                                             
    if is_train and TARGET_COLUMN in df.columns:
        df = df.dropna(subset=[TARGET_COLUMN])
        dedup_cols = [c for c in df.columns if c != "ID"]
        df = df.drop_duplicates(subset=dedup_cols)

    return df.reset_index(drop=True)
