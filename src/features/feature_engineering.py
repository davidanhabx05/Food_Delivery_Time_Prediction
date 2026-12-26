"""Module kỹ nghệ đặc trưng (Feature Engineering).

Tất cả các đặc trưng ở đây đều được tính độc lập trên từng dòng dữ liệu gốc:
1. distance_km       : Khoảng cách đường chim bay Haversine giữa quán và khách (km).
2. traffic_level     : Mật độ giao thông dạng thứ bậc (Low=1 -> Jam=4).
3. festival          : Cờ ngày lễ hội (No=0, Yes=1).
4. order_hour        : Giờ đặt hàng (0-23) + mã hóa chu kỳ sin/cos (23h gần 0h).
5. is_peak_hour      : Giờ cao điểm ăn trưa (11-13h) và ăn tối (18-21h).
6. day_of_week       : Thứ trong tuần (0=Thứ 2 -> 6=Chủ nhật) + is_weekend.
7. prep_time_min     : Thời gian chuẩn bị món (CHỈ tạo khi USE_PREP_TIME=True).
8. city_code         : Mã thành phố trích từ tiền tố của Delivery_person_ID.
"""

import numpy as np
import pandas as pd

from config import (
    COORDINATE_COLUMNS,
    TRAFFIC_MAP,
    FESTIVAL_MAP,
    DROP_AFTER_FE_COLUMNS,
    USE_PREP_TIME,
)


def haversine_km(lat1, lon1, lat2, lon2):
    """Tính khoảng cách đường chim bay (km) giữa 2 cặp tọa độ GPS bằng công thức Haversine.

    Lưu ý: Đây là khoảng cách đường chim bay trên mặt cầu (R = 6371 km),
    không phải chiều dài quãng đường thực tế theo mạng lưới giao thông.
    """
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
                                                                      
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def add_distance_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm cột distance_km nếu đủ 4 cột tọa độ hợp lệ."""
    df = df.copy()
    if all(col in df.columns for col in COORDINATE_COLUMNS):
        dist = haversine_km(
            df[COORDINATE_COLUMNS[0]],
            df[COORDINATE_COLUMNS[1]],
            df[COORDINATE_COLUMNS[2]],
            df[COORDINATE_COLUMNS[3]],
        )
                                                                                                        
        df["distance_km"] = np.where(dist <= 100.0, dist, np.nan)
    return df


def add_time_features(df: pd.DataFrame, use_prep_time: bool = USE_PREP_TIME) -> pd.DataFrame:
    """Trích xuất các đặc trưng thời gian và kiểm soát rò rỉ dữ liệu theo mốc dự báo."""
    df = df.copy()

                                                                           
    order_min = df["order_minutes"] if "order_minutes" in df.columns else pd.Series(np.nan, index=df.index)
    picked_min = df["picked_minutes"] if "picked_minutes" in df.columns else pd.Series(np.nan, index=df.index)

    if use_prep_time and "order_minutes" in df.columns and "picked_minutes" in df.columns:
        prep = (picked_min - order_min) % 1440.0                                                 
        df["prep_time_min"] = prep.where(prep <= 120.0)                                 
                                                                                       
        effective_min = order_min.fillna(picked_min)
    else:
        effective_min = order_min

                                                                     
    if "order_minutes" in df.columns:
        df["order_hour"] = np.floor(effective_min / 60.0)
        df["order_hour_sin"] = np.sin(2.0 * np.pi * df["order_hour"] / 24.0)
        df["order_hour_cos"] = np.cos(2.0 * np.pi * df["order_hour"] / 24.0)
        df["is_peak_hour"] = df["order_hour"].isin([11, 12, 13, 18, 19, 20, 21]).astype(float)
        df.loc[df["order_hour"].isna(), "is_peak_hour"] = np.nan

                                   
    if "Order_Date" in df.columns:
        dt = pd.to_datetime(df["Order_Date"], errors="coerce")
        df["day_of_week"] = dt.dt.dayofweek.astype(float)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)
        df.loc[df["day_of_week"].isna(), "is_weekend"] = np.nan

    return df


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Chuyển đổi các biến nghiệp vụ có thứ bậc và trích mã thành phố."""
    df = df.copy()

    if "Road_traffic_density" in df.columns:
        df["traffic_level"] = df["Road_traffic_density"].map(TRAFFIC_MAP)

    if "Festival" in df.columns:
        df["festival"] = df["Festival"].map(FESTIVAL_MAP)

    if "Delivery_person_ID" in df.columns:
                                                                  
        df["city_code"] = df["Delivery_person_ID"].astype(str).str.extract(r"^([A-Za-z]+)RES")[0]

    return df


def build_feature_dataframe(df: pd.DataFrame, use_prep_time: bool = USE_PREP_TIME) -> pd.DataFrame:
    """Chạy toàn bộ chuỗi Feature Engineering và loại bỏ các cột thô/định danh không dùng."""
    df = add_distance_feature(df)
    df = add_time_features(df, use_prep_time=use_prep_time)
    df = add_domain_features(df)

    cols_to_drop = [c for c in DROP_AFTER_FE_COLUMNS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    return df
