"""Module tính toán 5 độ đo đánh giá hồi quy & vẽ biểu đồ phân tích lỗi."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                                              
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
    median_absolute_error,
)


def regression_metrics(y_true, y_pred) -> dict:
    """Tính đầy đủ 5 độ đo hồi quy chính (MAE, MSE, RMSE, R2, MAPE) + MedAE tham khảo."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE (%)": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "MedAE": float(median_absolute_error(y_true, y_pred)),
    }


def plot_error_diagnostics(y_true, y_pred, model_name: str, save_path: Path) -> None:
    """Vẽ 2 biểu đồ chẩn đoán lỗi (Mục 5.4 tài liệu):
    1. Actual vs Predicted (so với đường chuẩn y = x).
    2. Residual Distribution (phân phối sai số y_true - y_pred).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)

                                    
    axes[0].scatter(y_true, y_pred, alpha=0.25, s=12, color="#2563EB", edgecolors="none")
    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    axes[0].plot([min_v, max_v], [min_v, max_v], color="#DC2626", linestyle="--", linewidth=1.6, label="y = x (Hoàn hảo)")
    axes[0].set_title(f"{model_name}: Thực tế vs Dự đoán")
    axes[0].set_xlabel("Thời gian thực tế (phút)")
    axes[0].set_ylabel("Thời gian dự đoán (phút)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

                                              
    axes[1].hist(residuals, bins=35, color="#0D9488", edgecolor="white", alpha=0.85)
    axes[1].axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Sai số = 0")
    axes[1].set_title(f"{model_name}: Phân phối phần dư (Actual - Predicted)")
    axes[1].set_xlabel("Phần dư (phút)")
    axes[1].set_ylabel("Số lượng đơn hàng")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
