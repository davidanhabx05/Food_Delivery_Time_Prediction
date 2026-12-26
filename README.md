# Food Delivery Time Prediction

## Chạy nhanh trên Windows

### 1. Chuẩn bị project

Cài [Git LFS](https://git-lfs.com/), sau đó mở PowerShell:

```powershell
git lfs install
git clone https://github.com/davidanhabx05/Food_Delivery_Time_Prediction.git
cd Food_Delivery_Time_Prediction
git lfs pull
```

Nếu đã có project trên máy, chỉ cần mở PowerShell tại thư mục project và chạy:

```powershell
git lfs pull
```

### 2. Cài thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo, chạy lệnh sau một lần rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 3. Khởi chạy ứng dụng

Chạy giao diện dự đoán:

```powershell
streamlit run app.py
```

Chạy các lệnh từ thư mục gốc project:

```powershell
# Huấn luyện 10 mô hình và tạo bảng/biểu đồ so sánh
python main.py --all

# Chỉ tổng hợp và so sánh các mô hình đã huấn luyện
python main.py --compare

# Dự đoán dữ liệu trong data/raw/test.csv
python main.py --predict

# Tinh chỉnh siêu tham số
python main.py --tune
```

### 4. Chạy kiểm thử

```powershell
pytest -v
```

Kết quả huấn luyện và dự đoán được lưu trong thư mục `outputs/`.
