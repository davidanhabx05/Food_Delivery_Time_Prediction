# CODE REVIEW & HƯỚNG DẪN ĐỌC HIỂU PROJECT

Tài liệu này tóm tắt kết quả rà soát (Code Review) bản starter template ban đầu so với dữ liệu thực tế `train.csv` (Kaggle Food Delivery Dataset), đồng thời giải thích kiến trúc của bản hoàn chỉnh để bạn dễ đọc hiểu và tự tin bảo vệ trước giảng viên.

---

## 1. Các lỗi nghiêm trọng đã phát hiện và khắc phục từ bản Template cũ

### Lỗi 1: Bóc tách biến mục tiêu `Time_taken(min)` bị lỗi 100% (`experiment.py`)
- **Trong template cũ:** Chỉ gọi `pd.to_numeric(df[target], errors="coerce")`.
- **Thực tế dữ liệu Kaggle:** Giá trị cột này là chuỗi `"(min) 24"`. Nếu gọi `pd.to_numeric` trực tiếp, toàn bộ 45.593 dòng biến thành `NaN` và chương trình văng lỗi `ValueError` khi chia train/test.
- **Cách đã sửa (`src/data/cleaning.py`):** Dùng biểu thức chính quy `str.extract(r"(\d+\.?\d*)")` để tách lấy số thực trước khi ép kiểu.

### Lỗi 2: Giá trị thiếu ẩn dạng chuỗi `"NaN "` không bị `isna()` phát hiện
- **Trong template cũ:** `basic_cleaning` chỉ `.strip()` khoảng trắng nên `"NaN "` trở thành chuỗi `"NaN"` (không phải `np.nan`). Hệ quả là các cột số (`Delivery_person_Age`, `Delivery_person_Ratings`, `multiple_deliveries`) bị nhận nhầm là biến phân loại (`object`) và đưa vào `OneHotEncoder`.
- **Cách đã sửa (`src/data/cleaning.py`):** Chuẩn hóa toàn bộ token `{"NaN", "nan", "None", ""}` thành `np.nan`, xóa tiền tố `"conditions "` trong `Weatherconditions`, sửa lỗi chính tả `"Metropolitian"` thành `"Metropolitan"`, và chuyển các cột số về đúng kiểu `float64`.

### Lỗi 3: Tọa độ GPS âm và tọa độ bằng 0 gây nổ khoảng cách Haversine
- **Trong template cũ:** Tính Haversine trực tiếp trên tọa độ thô.
- **Thực tế dữ liệu Kaggle:** Có ~431 dòng tọa độ mang dấu âm (nhưng Ấn Độ nằm ở bán cầu Bắc & Đông) và ~3.640 dòng tọa độ bằng `0.0` do lỗi GPS, tạo ra khoảng cách hàng nghìn km làm hỏng toàn bộ nhóm mô hình tuyến tính và KNN.
- **Cách đã sửa (`src/data/cleaning.py` & `src/features/feature_engineering.py`):** Lấy trị tuyệt đối cho tọa độ sai dấu, đặt tọa độ `< 1.0` độ và khoảng cách `> 100 km` thành `np.nan` để `SimpleImputer(strategy="median")` tự điền trong Pipeline (không rò rỉ dữ liệu).

### Lỗi 4: Nguy cơ Data Leakage từ mốc thời gian dự báo & bùng nổ số chiều One-Hot
- **Trong template cũ:** Các cột chuỗi `Order_Date`, `Time_Orderd`, `Time_Order_picked` bị giữ nguyên và đẩy thẳng vào `OneHotEncoder`, làm phình hàng trăm cột vô nghĩa. Ngoài ra, chưa tách rõ thời điểm dự báo.
- **Cách đã sửa (`config.py` & `src/features/feature_engineering.py`):**
  - Trích xuất thành đặc trưng có ý nghĩa: `order_hour`, `order_hour_sin/cos` (chu kỳ 24h), `is_peak_hour`, `day_of_week`, `is_weekend`, `traffic_level` (thứ bậc 1-4), `festival`, `city_code`.
  - Cung cấp cờ `USE_PREP_TIME` trong `config.py`: bật `True` nếu bài toán dự báo lúc tài xế đã nhận món ở quán, tắt `False` nếu dự báo ngay lúc khách vừa đặt món để đảm bảo 0% data leakage.

### Lỗi 5: SVR (Kernel RBF) bị treo máy trên 36.000+ dòng
- **Trong template cũ:** Chạy `SVR(kernel="rbf")` trực tiếp trên toàn bộ tập train (~36.474 dòng) có độ phức tạp $O(n^2 \sim n^3)$, mất 20-40 phút hoặc tràn RAM.
- **Cách đã sửa (`config.py` & `src/models/svr.py`):** Bổ sung tham số `SVR_MAX_TRAIN = 12000` (có in log rõ ràng và lưu vào file metadata để minh bạch khi viết báo cáo; muốn chạy toàn bộ chỉ cần đổi thành `None`).

### Lỗi 6: Bổ sung đủ 5 độ đo đánh giá + chẩn đoán lỗi tự động
- **Trong template cũ:** Chỉ tính 4 metrics (MAE, MSE, RMSE, R²).
- **Cách đã sửa (`src/evaluation/metrics.py` & `src/evaluation/compare_models.py`):** Tính đầy đủ **5 metrics** (`MAE`, `MSE`, `RMSE`, `R²`, `MAPE (%)`) cộng thêm `MedAE`, đo thời gian huấn luyện, so sánh Train vs Validation RMSE để phát hiện overfitting, tự động vẽ biểu đồ Actual vs Predicted, phân phối phần dư và Feature Importance.

---

## 2. Lộ trình đọc hiểu code trong 20 phút

Hãy đọc các file theo đúng thứ tự dữ liệu chảy qua hệ thống:
1. `config.py` — Xem đường dẫn, tên cột và các công tắc cấu hình (`RANDOM_STATE`, `USE_PREP_TIME`, `SVR_MAX_TRAIN`).
2. `src/data/cleaning.py` — Xem cách làm sạch từng lỗi của file CSV gốc mà không gây data leakage.
3. `src/features/feature_engineering.py` — Xem công thức Haversine và cách trích xuất đặc trưng thời gian/giao thông.
4. `src/preprocessing/preprocess.py` — Xem `ColumnTransformer` tách riêng luồng biến số và biến phân loại.
5. `src/models/experiment.py` — Trái tim của project: nối bước 2 → 3 → 4 → chia 80/20 → `fit` → tính 5 metrics → lưu `outputs/`.
6. `src/models/linear_regression.py` đến `xgboost_regressor.py` — Mỗi file chỉ ~15 dòng, cực kỳ sạch và dễ chỉnh siêu tham số.
7. `src/evaluation/compare_models.py` & `app.py` — Tổng hợp bảng xếp hạng, phân tích lỗi theo nhóm và chạy giao diện Streamlit.


---

## 3. Kết quả kiểm chứng trực tiếp trên dữ liệu thật (`train.csv` & `test.csv`)

Đã chạy kiểm chứng toàn bộ pipeline trên 2 file gốc từ Kaggle:
- **`train.csv`**: 45.593 dòng × 20 cột (`Order_Date` từ `11-02-2022` đến `06-04-2022`).
- **`test.csv`**: 11.399 dòng × 19 cột (không có cột `Time_taken(min)`, cùng khoảng thời gian và cùng 22 mã thành phố `city_code` với `train.csv` — không có distribution shift hay nhãn lạ).
- **Các ngoại lệ thật đã được `src/data/cleaning.py` xử lý chính xác:**
  - Chuỗi `"NaN "` ẩn trong 9 cột (nhiều nhất: `Delivery_person_Ratings` 1.908 dòng, `Delivery_person_Age` 1.854 dòng, `Time_Orderd` 1.731 dòng).
  - Tọa độ âm: 431 dòng ở train, 114 dòng ở test → lấy trị tuyệt đối.
  - Tọa độ bằng `0.0` (< 1 độ): 3.640 dòng ở train, 870 dòng ở test → gán `np.nan` để imputer điền trong Pipeline.
  - Tuổi `< 18` (giá trị `15`): 38 dòng ở train, 9 dòng ở test; điểm đánh giá `> 5` (giá trị `6.0`): 53 dòng ở train, 10 dòng ở test → gán `np.nan`.
  - Sau khi làm sạch, khoảng cách Haversine `distance_km` sạch hoàn toàn trong khoảng `[1.47 km, 20.97 km]`, `prep_time_min` trong `[5.0, 15.0]` phút.
- **Lưu ý phân tích cho báo cáo:**
  - `KNN Regressor` dùng `weights="distance"` nên `Train_RMSE ≈ 0.0007` (khớp tuyệt đối chính nó), cần so sánh dựa trên `Validation RMSE = 5.4488`.
  - Nhóm đơn hàng bị khuyết `traffic_level` / `Weatherconditions` (127 đơn trên tập validation) có MAE trung bình `~5.68 phút`, cao gần gấp đôi nhóm có đủ dữ liệu (`2.77–3.68 phút`).
