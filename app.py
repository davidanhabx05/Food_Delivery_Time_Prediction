"""Giao diện Web demo cơ bản (Streamlit) để trình diễn dự đoán thời gian giao đồ ăn.

Cách chạy sau khi đã huấn luyện ít nhất 1 mô hình:
    streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import METRICS_DIR, MODELS_DIR, TRAFFIC_MAP, USE_PREP_TIME
from src.models.experiment import slugify_model_name

st.set_page_config(page_title="Dự báo Thời gian Giao Đồ Ăn", page_icon="🛵", layout="centered")

st.title("🛵 Dự báo Thời gian Giao Đồ Ăn (ETA)")
st.caption("Demo học máy sử dụng Pipeline đã huấn luyện từ project Food Delivery Time Prediction")

                                                              
model_files = sorted(MODELS_DIR.glob("*.joblib"))
if not model_files:
    st.error("Chưa tìm thấy mô hình nào trong `outputs/models/`. Hãy chạy trước lệnh: `python -m src.models.xgboost_regressor` hoặc `python main.py --all`.")
    st.stop()

                                                            
default_idx = 0
metrics_df = None
metrics_path = METRICS_DIR / "model_comparison.csv"
if metrics_path.exists():
    metrics_df = pd.read_csv(metrics_path).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    best_slug = slugify_model_name(metrics_df.iloc[0]["Model"])
    for idx, f in enumerate(model_files):
        if f.stem == best_slug:
            default_idx = idx
            break

selected_file = st.sidebar.selectbox(
    "Chọn mô hình dự đoán",
    options=model_files,
    index=default_idx,
    format_func=lambda p: p.stem.replace("_", " ").title(),
)

@st.cache_resource
def load_pipeline(path_str: str):
    return joblib.load(path_str)

pipeline = load_pipeline(str(selected_file))

if metrics_df is not None:
    with st.expander("📊 Xem bảng so sánh kết quả các mô hình đã huấn luyện"):
        st.dataframe(metrics_df[["Model", "MAE", "MSE", "RMSE", "R2", "MAPE (%)"]], use_container_width=True)

st.subheader("1. Thông tin Tài xế & Điều kiện giao hàng")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Tuổi tài xế", min_value=18, max_value=60, value=28)
    ratings = st.slider("Điểm đánh giá tài xế", min_value=1.0, max_value=5.0, value=4.7, step=0.1)
    vehicle_cond = st.selectbox("Tình trạng xe (0: Kém -> 3: Tốt)", [0, 1, 2, 3], index=2)
    vehicle_type = st.selectbox("Loại xe", ["motorcycle", "scooter", "electric_scooter", "bicycle"])
    multiple_deliv = st.selectbox("Số đơn giao ghép", [0, 1, 2, 3], index=1)

with col2:
    traffic = st.selectbox("Mật độ giao thông", ["Low", "Medium", "High", "Jam"], index=1)
    weather = st.selectbox("Thời tiết", ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"])
    order_type = st.selectbox("Loại đơn hàng", ["Snack", "Meal", "Drinks", "Buffet"])
    city = st.selectbox("Khu vực", ["Metropolitan", "Urban", "Semi-Urban"])
    festival = st.selectbox("Ngày lễ hội?", ["No", "Yes"])
    city_code = st.selectbox(
        "Mã thành phố (City Code)",
        ["INDO", "BANG", "MUM", "PUNE", "HYD", "CHEN", "JAP", "KOL", "COIMB", "SUR",
         "VAD", "MYS", "RANCHI", "DEH", "GOA", "AGR", "ALH", "AURG", "BHP", "KNP", "KOC", "LUDH"],
        index=0,
    )

st.subheader("2. Thông tin Khoảng cách & Thời gian")
c3, c4, c5 = st.columns(3)
with c3:
    distance_km = st.number_input("Khoảng cách (km)", min_value=0.5, max_value=30.0, value=6.0, step=0.5)
with c4:
    order_hour = st.slider("Giờ đặt đơn (0 - 23h)", min_value=0, max_value=23, value=19)
with c5:
    day_of_week = st.selectbox(
        "Thứ trong tuần",
        options=[0, 1, 2, 3, 4, 5, 6],
        index=4,
        format_func=lambda d: ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"][d],
    )

prep_time = 15.0
if USE_PREP_TIME:
    prep_time = st.number_input("Thời gian nhà hàng chuẩn bị món (phút)", min_value=5, max_value=60, value=15)

if st.button("🚀 Dự đoán thời gian giao", type="primary", use_container_width=True):
    row = {
        "Delivery_person_Age": float(age),
        "Delivery_person_Ratings": float(ratings),
        "Vehicle_condition": int(vehicle_cond),
        "Weatherconditions": weather,
        "Type_of_order": order_type,
        "Type_of_vehicle": vehicle_type,
        "multiple_deliveries": float(multiple_deliv),
        "City": city,
        "distance_km": float(distance_km),
        "order_hour": float(order_hour),
        "order_hour_sin": float(np.sin(2.0 * np.pi * order_hour / 24.0)),
        "order_hour_cos": float(np.cos(2.0 * np.pi * order_hour / 24.0)),
        "is_peak_hour": 1.0 if order_hour in [11, 12, 13, 18, 19, 20, 21] else 0.0,
        "day_of_week": float(day_of_week),
        "is_weekend": 1.0 if day_of_week >= 5 else 0.0,
        "traffic_level": float(TRAFFIC_MAP[traffic]),
        "festival": 1.0 if festival == "Yes" else 0.0,
        "city_code": city_code,
    }
    if USE_PREP_TIME:
        row["prep_time_min"] = float(prep_time)

    input_df = pd.DataFrame([row])
    pred_min = float(pipeline.predict(input_df)[0])

    st.success(f"⏱️ Thời gian giao hàng dự kiến: **{pred_min:.1f} phút** (khoảng **{round(pred_min)} phút**)")
