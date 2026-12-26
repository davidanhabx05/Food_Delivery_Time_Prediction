# Food Delivery Time Prediction Using 10 Machine Learning Models

Project hoàn chỉnh dự đoán thời gian giao đồ ăn (`Time_taken(min)`) bằng **10 mô hình hồi quy độc lập** và **5 độ đo đánh giá** (`MAE`, `MSE`, `RMSE`, `R²`, `MAPE`), tổ chức theo chuẩn kỹ thuật phần mềm cho Visual Studio Code kèm giao diện demo Streamlit.

*(Hai file dữ liệu gốc `train.csv` và `test.csv` đã được đặt sẵn trong `data/raw/` — giải nén ra là chạy được ngay).*

---

## 1. Cài đặt môi trường trên VS Code (Windows)

Mở thư mục `Food_Delivery_Time_Prediction` bằng VS Code, mở Terminal (`Ctrl + ~`) và chạy lần lượt:

```powershell
# 1. Tạo môi trường ảo
python -m venv .venv

# 2. Kích hoạt môi trường ảo (PowerShell)
.\.venv\Scripts\Activate.ps1

# (Nếu PowerShell báo lỗi đỏ quyền chạy script, chạy 1 lần lệnh sau rồi chạy lại bước 2)
# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 3. Nâng cấp pip và cài đặt toàn bộ thư viện
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Kiểm tra hệ thống bằng Unit Test

```powershell
pytest -v
```

## 3. Chạy từng mô hình độc lập (10 chương trình riêng biệt)

Chạy từ thư mục gốc project (`Food_Delivery_Time_Prediction/`):

```powershell
python -m src.models.linear_regression
python -m src.models.ridge_regression
python -m src.models.lasso_regression
python -m src.models.elastic_net
python -m src.models.knn_regressor
python -m src.models.svr
python -m src.models.decision_tree
python -m src.models.random_forest
python -m src.models.gradient_boosting
python -m src.models.xgboost_regressor
```

Hoặc chạy tuần tự toàn bộ 10 mô hình + xuất bảng & biểu đồ so sánh bằng 1 lệnh duy nhất:

```powershell
python main.py --all
```

## 4. Tinh chỉnh siêu tham số (Hyperparameter Tuning)

```powershell
# Tự động tìm siêu tham số tối ưu cho mô hình mạnh nhất bằng RandomizedSearchCV (chỉ trên Train)
python main.py --tune

# Hoặc chỉ định rõ mô hình cần tune:
python -m src.models.tune_best_model --model xgboost --n-iter 15 --cv 5
python -m src.models.tune_best_model --model random_forest --n-iter 12 --cv 5
```

## 5. Xem bảng xếp hạng, phân tích lỗi và dự đoán trên `test.csv`

```powershell
# Tổng hợp kết quả và vẽ biểu đồ so sánh 10 mô hình
python main.py --compare

# Dùng mô hình tốt nhất dự đoán cho file data/raw/test.csv
python main.py --predict
```

Toàn bộ kết quả tự động lưu tại:
- `outputs/metrics/model_comparison.csv` — Bảng so sánh 10 mô hình × 5 metrics.
- `outputs/figures/` — Biểu đồ so sánh, Actual vs Predicted, Residual & Feature Importance.
- `outputs/predictions/` — Dự đoán `y_true` và `y_pred` của từng mô hình.
- `outputs/models/` — Pipeline đã huấn luyện (`.joblib`).

## 6. Chạy giao diện demo UI (Streamlit)

```powershell
streamlit run app.py
```

Trình duyệt sẽ mở giao diện web để nhập thông số đơn hàng và hiển thị thời gian giao hàng dự kiến.

## 7. Chạy 6 Jupyter Notebook khám phá dữ liệu (EDA)

Mở các file trong thư mục `notebooks/` (`01_data_understanding.ipynb` → `06_model_comparison.ipynb`), bấm **Select Kernel** ở góc phải trên cùng của VS Code và chọn môi trường **`.venv`** để chạy.

## 8. Đọc hiểu & Code Review

Mở file `CODE_REVIEW.md` để xem chi tiết các lỗi đã được khắc phục từ bản template ban đầu, kiểm chứng trên dữ liệu thật và lộ trình đọc hiểu code.
