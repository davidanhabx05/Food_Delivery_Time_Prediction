"""Unit tests kiểm tra tính đúng đắn của các module xử lý dữ liệu, feature và metrics.
Chạy kiểm thử từ thư mục gốc bằng lệnh:
    pytest -v
"""

import numpy as np
import pandas as pd
import pytest

from src.data.cleaning import basic_cleaning, clean_food_delivery_data, time_to_minutes
from src.features.feature_engineering import haversine_km, build_feature_dataframe
from src.preprocessing.preprocess import build_preprocessor
from src.evaluation.metrics import regression_metrics


def test_basic_cleaning_strips_column_names_and_text():
    df = pd.DataFrame({" name ": [" Alice ", " NaN "]})
    result = basic_cleaning(df)
    assert "name" in result.columns
    assert result.loc[0, "name"] == "Alice"
    assert pd.isna(result.loc[1, "name"])


def test_time_to_minutes_formats():
    assert time_to_minutes("11:30:00") == 690.0
    assert time_to_minutes("00:15:00") == 15.0
    assert time_to_minutes("0.5") == 720.0
    assert pd.isna(time_to_minutes("NaN"))


def test_clean_food_delivery_handles_kaggle_quirks():
    df = pd.DataFrame({
        "ID": ["0x1", "0x2"],
        "Delivery_person_ID": ["INDORES13DEL02 ", "BANGRES01DEL01 "],
        "Delivery_person_Age": ["30", "NaN "],
        "Delivery_person_Ratings": ["4.8", "6.0"],                  
        "Restaurant_latitude": [-22.745049, 0.0],                                  
        "Restaurant_longitude": [75.892471, 0.0],
        "Delivery_location_latitude": [22.765049, 0.01],
        "Delivery_location_longitude": [75.912471, 0.01],
        "Order_Date": ["19-03-2022", "20-03-2022"],
        "Time_Orderd": ["23:55:00", "12:00:00"],
        "Time_Order_picked": ["00:10:00", "12:15:00"],
        "Weatherconditions": ["conditions Sunny", "conditions NaN"],
        "Road_traffic_density": ["High ", "Jam "],
        "Vehicle_condition": [2, 1],
        "Type_of_order": ["Snack ", "Meal "],
        "Type_of_vehicle": ["motorcycle ", "scooter "],
        "multiple_deliveries": ["1", "NaN "],
        "Festival": ["No ", "Yes "],
        "City": ["Metropolitian ", "Urban "],
        "Time_taken(min)": ["(min) 24", "(min) 35"],
    })
    cleaned = clean_food_delivery_data(df, is_train=True)
    assert cleaned["Time_taken"].tolist() == [24.0, 35.0]
    assert cleaned.loc[0, "Weatherconditions"] == "Sunny"
    assert pd.isna(cleaned.loc[1, "Weatherconditions"])
    assert pd.isna(cleaned.loc[1, "Delivery_person_Ratings"])
    assert cleaned.loc[0, "Restaurant_latitude"] == pytest.approx(22.745049)
    assert pd.isna(cleaned.loc[1, "Restaurant_latitude"])
    assert cleaned.loc[0, "City"] == "Metropolitan"


def test_feature_engineering_and_leakage_toggle():
    df = pd.DataFrame({
        "ID": ["0x1"],
        "Delivery_person_ID": ["INDORES13DEL02"],
        "Delivery_person_Age": ["30"],
        "Delivery_person_Ratings": ["4.8"],
        "Restaurant_latitude": [22.745049],
        "Restaurant_longitude": [75.892471],
        "Delivery_location_latitude": [22.765049],
        "Delivery_location_longitude": [75.912471],
        "Order_Date": ["19-03-2022"],
        "Time_Orderd": ["23:55:00"],
        "Time_Order_picked": ["00:10:00"],
        "Weatherconditions": ["conditions Sunny"],
        "Road_traffic_density": ["High"],
        "Vehicle_condition": [2],
        "Type_of_order": ["Snack"],
        "Type_of_vehicle": ["motorcycle"],
        "multiple_deliveries": ["1"],
        "Festival": ["No"],
        "City": ["Urban"],
        "Time_taken(min)": ["(min) 24"],
    })
    cleaned = clean_food_delivery_data(df, is_train=True)

    fe_with_prep = build_feature_dataframe(cleaned, use_prep_time=True)
    assert "prep_time_min" in fe_with_prep.columns
    assert fe_with_prep.loc[0, "prep_time_min"] == pytest.approx(15.0)
    assert fe_with_prep.loc[0, "distance_km"] == pytest.approx(3.025, abs=0.05)
    assert fe_with_prep.loc[0, "city_code"] == "INDO"

    fe_no_prep = build_feature_dataframe(cleaned, use_prep_time=False)
    assert "prep_time_min" not in fe_no_prep.columns


def test_preprocessor_handles_missing_and_unknown_categories():
    X_tr = pd.DataFrame({
        "distance_km": [2.0, np.nan, 10.0],
        "Weatherconditions": ["Sunny", np.nan, "Fog"],
    })
    X_val = pd.DataFrame({
        "distance_km": [np.nan],
        "Weatherconditions": ["UnseenWeather"],
    })
    prep = build_preprocessor(X_tr, scale_numeric=True)
    Xt = prep.fit_transform(X_tr)
    Xv = prep.transform(X_val)
    assert not np.isnan(Xt).any()
    assert not np.isnan(Xv).any()


def test_regression_metrics_perfect_prediction():
    y = np.array([10.0, 20.0, 30.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0.0
    assert m["MSE"] == 0.0
    assert m["RMSE"] == 0.0
    assert m["R2"] == 1.0
    assert m["MAPE (%)"] == 0.0
