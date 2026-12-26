"""Điểm vào trung tâm (CLI) cho project Food Delivery Time Prediction.

Các cách chạy từ thư mục gốc project:
1. Chạy từng mô hình riêng lẻ (khuyên dùng để đọc hiểu và chụp báo cáo):
   python -m src.models.linear_regression
   python -m src.models.ridge_regression
   ...
   python -m src.models.xgboost_regressor

2. Chạy tuần tự cả 10 mô hình + tự động tổng hợp biểu đồ so sánh:
   python main.py --all

3. Tối ưu siêu tham số cho mô hình tốt nhất (RandomizedSearchCV trên Train):
   python main.py --tune

4. Tổng hợp và vẽ biểu đồ so sánh các mô hình đã chạy:
   python main.py --compare

5. Dự đoán trên file data/raw/test.csv bằng mô hình tốt nhất:
   python main.py --predict
"""

import argparse
import importlib
import joblib
import pandas as pd

from config import METRICS_DIR, MODELS_DIR, PREDICTIONS_DIR, TEST_PATH, USE_PREP_TIME
from src.data.load_data import load_test_data
from src.data.cleaning import clean_food_delivery_data
from src.features.feature_engineering import build_feature_dataframe
from src.evaluation.compare_models import compare_all_models
from src.models.experiment import slugify_model_name
from src.models.tune_best_model import tune_model


ALL_MODEL_MODULE_NAMES = [
    "src.models.linear_regression",
    "src.models.ridge_regression",
    "src.models.lasso_regression",
    "src.models.elastic_net",
    "src.models.knn_regressor",
    "src.models.svr",
    "src.models.decision_tree",
    "src.models.random_forest",
    "src.models.gradient_boosting",
    "src.models.xgboost_regressor",
]


def run_all_models():
    for mod_name in ALL_MODEL_MODULE_NAMES:
        try:
            module = importlib.import_module(mod_name)
            module.main()
        except ModuleNotFoundError as exc:
            print(f"[CẢNH BÁO] Bỏ qua {mod_name} vì thiếu thư viện: {exc}. Hãy chạy: pip install -r requirements.txt")
    compare_all_models()


def predict_kaggle_test():
    """Sử dụng mô hình tốt nhất trong outputs/models/ để dự đoán cho data/raw/test.csv."""
    metrics_path = METRICS_DIR / "model_comparison.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("Chưa có bảng model_comparison.csv. Hãy train mô hình trước!")

    df_metrics = pd.read_csv(metrics_path).sort_values(by="RMSE", ascending=True)
    best_name = df_metrics.iloc[0]["Model"]
    best_slug = slugify_model_name(best_name)
    model_path = MODELS_DIR / f"{best_slug}.joblib"

    pipeline = joblib.load(model_path)
    raw_test = load_test_data(TEST_PATH)
    clean_test = clean_food_delivery_data(raw_test, is_train=False)
    X_kaggle_test = build_feature_dataframe(clean_test, use_prep_time=USE_PREP_TIME)

    if "Time_taken" in X_kaggle_test.columns:
        X_kaggle_test = X_kaggle_test.drop(columns=["Time_taken"])

    preds = pipeline.predict(X_kaggle_test)
    out = pd.DataFrame({
        "ID": raw_test["ID"].astype(str).str.strip() if "ID" in raw_test.columns else range(len(preds)),
        "Predicted_Time_taken(min)": preds.round(2),
    })
    out_path = PREDICTIONS_DIR / f"kaggle_test_predictions_{best_slug}.csv"
    out.to_csv(out_path, index=False)
    print(f"Đã dự đoán {len(out):,} đơn trong test.csv bằng mô hình '{best_name}'.")
    print(f"File kết quả: {out_path}")
    print(out.head().to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Food Delivery Time Prediction CLI")
    parser.add_argument("--all", action="store_true", help="Chạy tuần tự cả 10 mô hình và tổng hợp so sánh")
    parser.add_argument("--tune", action="store_true", help="Tinh chỉnh siêu tham số cho mô hình mạnh nhất")
    parser.add_argument("--compare", action="store_true", help="So sánh và vẽ biểu đồ các mô hình đã chạy")
    parser.add_argument("--predict", action="store_true", help="Dự đoán cho data/raw/test.csv bằng mô hình tốt nhất")
    args = parser.parse_args()

    if args.all:
        run_all_models()
    elif args.tune:
        tune_model()
    elif args.compare:
        compare_all_models()
    elif args.predict:
        predict_kaggle_test()
    else:
        print("Food Delivery Time Prediction Project")
        print("-------------------------------------")
        print("1) Chạy từng mô hình riêng lẻ:")
        print("   python -m src.models.linear_regression")
        print("   python -m src.models.xgboost_regressor")
        print("2) Chạy toàn bộ 10 mô hình + so sánh:")
        print("   python main.py --all")
        print("3) Tinh chỉnh siêu tham số (Hyperparameter Tuning):")
        print("   python main.py --tune")
        print("4) Xem bảng & biểu đồ so sánh:")
        print("   python main.py --compare")
        print("5) Dự đoán file data/raw/test.csv:")
        print("   python main.py --predict")
        print("6) Mở giao diện demo UI (Streamlit):")
        print("   streamlit run app.py")


if __name__ == "__main__":
    main()
