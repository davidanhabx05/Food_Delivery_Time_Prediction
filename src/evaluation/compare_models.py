"""Module tổng hợp, vẽ biểu đồ so sánh 10 mô hình & phân tích lỗi chuyên sâu.

Chạy sau khi đã huấn luyện các mô hình:
    python -m src.evaluation.compare_models
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import METRICS_DIR, FIGURES_DIR, PREDICTIONS_DIR, MODELS_DIR
from src.models.experiment import slugify_model_name


def plot_model_comparison(df: pd.DataFrame, save_dir: Path = FIGURES_DIR) -> None:
    """Vẽ biểu đồ cột ngang so sánh RMSE, MAE, R2 và MAPE của 10 mô hình."""
    save_dir.mkdir(parents=True, exist_ok=True)
    df_plot = df.sort_values(by="RMSE", ascending=False)                                               

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

             
    axes[0, 0].barh(df_plot["Model"], df_plot["RMSE"], color="#2563EB")
    axes[0, 0].set_title("So sánh RMSE (Thấp hơn = Tốt hơn)")
    axes[0, 0].set_xlabel("RMSE (phút)")
    axes[0, 0].grid(axis="x", alpha=0.3)

            
    axes[0, 1].barh(df_plot["Model"], df_plot["MAE"], color="#0D9488")
    axes[0, 1].set_title("So sánh MAE (Thấp hơn = Tốt hơn)")
    axes[0, 1].set_xlabel("MAE (phút)")
    axes[0, 1].grid(axis="x", alpha=0.3)

                 
    df_r2 = df.sort_values(by="R2", ascending=True)
    axes[1, 0].barh(df_r2["Model"], df_r2["R2"], color="#D97706")
    axes[1, 0].set_title("So sánh R² Score (Cao hơn = Tốt hơn)")
    axes[1, 0].set_xlabel("R²")
    axes[1, 0].grid(axis="x", alpha=0.3)

                 
    axes[1, 1].barh(df_plot["Model"], df_plot["MAPE (%)"], color="#DC2626")
    axes[1, 1].set_title("So sánh MAPE % (Thấp hơn = Tốt hơn)")
    axes[1, 1].set_xlabel("MAPE (%)")
    axes[1, 1].grid(axis="x", alpha=0.3)

    plt.suptitle("So sánh hiệu năng 10 mô hình hồi quy (Tập Validation)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_dir / "model_comparison_4metrics.png", bbox_inches="tight")
    plt.close(fig)


def analyze_best_model_errors(best_model_name: str) -> None:
    """Phân tích sai số theo nhóm (traffic, weather, city) & trích xuất Feature Importance."""
    slug = slugify_model_name(best_model_name)
    pred_path = PREDICTIONS_DIR / f"{slug}.csv"
    model_path = MODELS_DIR / f"{slug}.joblib"

    if pred_path.exists():
        pred_df = pd.read_csv(pred_path)
        print(f"\n--- PHÂN TÍCH LỖI THEO NHÓM ({best_model_name}) ---")
        for col in ["traffic_level", "Weatherconditions", "City"]:
            if col in pred_df.columns:
                grp = pred_df.groupby(col, dropna=False)["abs_error"].agg(["count", "mean"]).round(3)
                grp.columns = ["Số đơn", "MAE (phút)"]
                print(f"\nTheo {col}:")
                print(grp.to_string())

                                                                               
        print("\nTop 5 đơn hàng có sai số tuyệt đối lớn nhất:")
        cols_show = [c for c in ["distance_km", "traffic_level", "Weatherconditions", "y_true", "y_pred", "abs_error"]
                     if c in pred_df.columns]
        print(pred_df.sort_values(by="abs_error", ascending=False)[cols_show].head(5).to_string(index=False))

                                                                    
    if model_path.exists():
        pipe = joblib.load(model_path)
        reg = pipe.named_steps["model"]
        prep = pipe.named_steps["preprocessor"]
        if hasattr(reg, "feature_importances_"):
            feat_names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
            imp = pd.Series(reg.feature_importances_, index=feat_names).sort_values(ascending=False).head(15)[::-1]
            fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=140)
            ax.barh(imp.index, imp.values, color="#1D4ED8")
            ax.set_title(f"Top 15 đặc trưng quan trọng nhất ({best_model_name})")
            ax.set_xlabel("Độ quan trọng (Feature Importance)")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            fig.savefig(FIGURES_DIR / f"feature_importance_{slug}.png", bbox_inches="tight")
            plt.close(fig)
            print(f"\nĐã xuất biểu đồ Feature Importance: {FIGURES_DIR / f'feature_importance_{slug}.png'}")


def compare_all_models() -> pd.DataFrame:
    metrics_path = METRICS_DIR / "model_comparison.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(
            "Chưa có kết quả thực nghiệm! Hãy chạy ít nhất 1 mô hình trước (vd: python -m src.models.linear_regression)."
        )

    df = pd.read_csv(metrics_path).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    df.index += 1

    print("\n" + "=" * 85)
    print("BẢNG XẾP HẠNG SO SÁNH CÁC MÔ HÌNH (SẮP XẾP THEO RMSE TĂNG DẦN)")
    print("=" * 85)
    show_cols = [c for c in ["Model", "MAE", "MSE", "RMSE", "R2", "MAPE (%)", "MedAE", "Train_Time_s"] if c in df.columns]
    print(df[show_cols].to_string())

    plot_model_comparison(df)
    print(f"\nĐã lưu biểu đồ so sánh tại: {FIGURES_DIR / 'model_comparison_4metrics.png'}")

    best_model = df.iloc[0]["Model"]
    print(f"\n>>> MÔ HÌNH TỐT NHẤT HIỆN TẠI (THEO RMSE): {best_model} (RMSE={df.iloc[0]['RMSE']}, MAE={df.iloc[0]['MAE']}, R2={df.iloc[0]['R2']})")
    analyze_best_model_errors(best_model)
    return df


if __name__ == "__main__":
    compare_all_models()
