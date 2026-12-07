import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler


def load_data_and_scaler():
    """
    Nạp dữ liệu train/test đã xử lý từ data/processed/ và lấy thông tin
    khôi phục đơn vị gốc (°C) của biến mục tiêu `meantemp`.
    """
    X_train = np.load("data/processed/X_train.npy")
    y_train = np.load("data/processed/y_train.npy").reshape(-1)
    X_test = np.load("data/processed/X_test.npy")
    y_test = np.load("data/processed/y_test.npy").reshape(-1)

    # Tìm thông số min/max của biến mục tiêu (meantemp) để quy đổi về °C
    tmin, tmax = None, None
    scaler_candidates = [
        "data/processed/scaler.pkl",
        "data/processed/scaler.joblib",
        "data/processed/target_scaler.pkl",
        "data/processed/target_scaler.joblib",
    ]
    for path in scaler_candidates:
        if os.path.exists(path):
            scaler = joblib.load(path)
            if hasattr(scaler, "data_min_") and hasattr(scaler, "data_max_"):
                tmin = float(scaler.data_min_[0])
                tmax = float(scaler.data_max_[0])
                break

    # Dự phòng: tính lại min/max trên tập train gốc (cùng quy tắc với 1_preprocess / 2_train_anfis)
    if tmin is None or tmax is None:
        raw_train = "data/raw/DailyDelhiClimateTrain.csv"
        if os.path.exists(raw_train):
            df = pd.read_csv(raw_train, parse_dates=["date"]).sort_values("date")
            df = df.drop_duplicates("date")
            tmin = float(df["meantemp"].min())
            tmax = float(df["meantemp"].max())
        else:
            print("[WARN] Không tìm thấy scaler gốc -> đánh giá trên thang chuẩn hóa [0, 1].")
            tmin, tmax = 0.0, 1.0

    return X_train, y_train, X_test, y_test, tmin, tmax


def inverse_temp(y_norm: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    """Chuyển đổi giá trị chuẩn hóa [0, 1] về đơn vị nhiệt độ thực tế (°C)."""
    return y_norm * (tmax - tmin) + tmin


class MLPRegressorTorch(nn.Module):
    """Mạng nơron truyền thẳng (MLP) cơ sở dùng PyTorch để đối chiếu với ANFIS."""

    def __init__(self, in_features: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_predict_mlp(X_train, y_train, X_test, epochs=150, lr=0.005):
    """Huấn luyện và dự báo bằng mô hình MLP (Artificial Neural Network)."""
    torch.manual_seed(42)
    model = MLPRegressorTorch(in_features=X_train.shape[1], hidden_dim=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_te_t).numpy().reshape(-1)
    return y_pred


def evaluate_metrics(y_true_c: np.ndarray, y_pred_c: np.ndarray) -> dict:
    """Tính các chỉ số đánh giá hồi quy trên đơn vị thực tế (°C)."""
    mse = float(mean_squared_error(y_true_c, y_pred_c))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_c, y_pred_c))
    r2 = float(r2_score(y_true_c, y_pred_c))

    mask = np.abs(y_true_c) > 1e-6
    mape = float(np.mean(np.abs((y_true_c[mask] - y_pred_c[mask]) / y_true_c[mask])) * 100.0)

    return {
        "RMSE (°C)": round(rmse, 4),
        "MAE (°C)": round(mae, 4),
        "MSE (°C²)": round(mse, 4),
        "MAPE (%)": round(mape, 2),
        "R2_Score": round(r2, 4),
    }


def plot_predictions_comparison(y_true_c, preds_dict, save_path):
    """Vẽ biểu đồ chuỗi thời gian so sánh nhiệt độ thực tế và dự báo của các mô hình."""
    plt.figure(figsize=(12, 5.2))
    x_axis = np.arange(1, len(y_true_c) + 1)

    plt.plot(x_axis, y_true_c, label="Thực tế (Actual)", color="#111111", lw=2.3)

    styles = {
        "ANFIS (Hybrid)": {"color": "#D90429", "ls": "-", "lw": 2.0},
        "MLP (ANN)": {"color": "#0077B6", "ls": "--", "lw": 1.6},
        "Random Forest": {"color": "#2A9D8F", "ls": "-.", "lw": 1.5},
        "SVR (RBF)": {"color": "#F4A261", "ls": ":", "lw": 1.6},
        "Linear Regression": {"color": "#6C757D", "ls": "--", "lw": 1.3},
    }

    for name, pred in preds_dict.items():
        st = styles.get(name, {"ls": "--", "lw": 1.5})
        plt.plot(x_axis, pred, label=name, **st)

    plt.title("So sánh dự báo nhiệt độ ngày kế tiếp trên tập Test (Daily Delhi Climate)", fontsize=12.5, fontweight="bold")
    plt.xlabel("Ngày kiểm thử (Test Days)", fontsize=11)
    plt.ylabel("Nhiệt độ trung bình (°C)", fontsize=11)
    plt.legend(fontsize=9.5, ncol=2)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_metrics_bar(comp_df: pd.DataFrame, save_path: str):
    """Vẽ biểu đồ cột so sánh RMSE và MAE giữa các mô hình."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    models = comp_df["Model"].tolist()
    colors = ["#D90429" if m.startswith("ANFIS") else "#457B9D" for m in models]

    for ax, metric in zip(axes, ["RMSE (°C)", "MAE (°C)"]):
        vals = comp_df[metric].tolist()
        bars = ax.bar(models, vals, color=colors, width=0.55)
        ax.set_title(f"So sánh {metric} (Thấp hơn = Tốt hơn)", fontweight="bold")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_scatter_and_residuals(y_true_c: np.ndarray, y_pred_anfis_c: np.ndarray, save_path: str):
    """Vẽ biểu đồ phân tán Actual vs Predicted và phân phối sai số của ANFIS."""
    residuals = y_true_c - y_pred_anfis_c
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    # 1. Scatter Actual vs Predicted
    axes[0].scatter(y_true_c, y_pred_anfis_c, alpha=0.75, color="#0B3C5D", edgecolors="white")
    lims = [min(y_true_c.min(), y_pred_anfis_c.min()) - 1, max(y_true_c.max(), y_pred_anfis_c.max()) + 1]
    axes[0].plot(lims, lims, "r--", lw=1.8, label="Đường lý tưởng (y = x)")
    axes[0].set_title("ANFIS: Thực tế vs. Dự báo (°C)", fontweight="bold")
    axes[0].set_xlabel("Nhiệt độ thực tế (°C)")
    axes[0].set_ylabel("Nhiệt độ dự báo (°C)")
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # 2. Residual Histogram
    axes[1].hist(residuals, bins=18, color="#2A9D8F", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="#D90429", linestyle="--", lw=1.8, label="Sai số = 0")
    axes[1].set_title("Phân phối sai số dự báo ANFIS (Actual - Pred)", fontweight="bold")
    axes[1].set_xlabel("Sai số (°C)")
    axes[1].set_ylabel("Số ngày")
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    np.random.seed(42)
    os.makedirs("results/figures", exist_ok=True)

    # 1. Nạp dữ liệu và khôi phục thang đo °C
    X_train, y_train, X_test, y_test, tmin, tmax = load_data_and_scaler()
    y_test_c = inverse_temp(y_test, tmin, tmax)
    print(f"[INFO] Miền nhiệt độ khôi phục: [{tmin:.2f}°C, {tmax:.2f}°C] | Số mẫu Test: {len(y_test_c)}")

    predictions_c = {}
    records = []

    # 2. Nạp kết quả dự báo ANFIS từ file 2_train_anfis.py
    anfis_pred_path = "results/y_pred_anfis.npy"
    if not os.path.exists(anfis_pred_path):
        raise FileNotFoundError(
            "Chưa có results/y_pred_anfis.npy! Hãy chạy `python 2_train_anfis.py` trước."
        )

    y_pred_anfis_norm = np.load(anfis_pred_path).reshape(-1)
    y_pred_anfis_c = inverse_temp(y_pred_anfis_norm, tmin, tmax)
    predictions_c["ANFIS (Hybrid)"] = y_pred_anfis_c

    # Lấy thời gian huấn luyện cấu hình tối ưu từ bảng tuning nếu có
    anfis_time = None
    tuning_csv = "results/anfis_tuning_results.csv"
    if os.path.exists(tuning_csv):
        t_df = pd.read_csv(tuning_csv)
        best_row = t_df.loc[t_df["Val_MSE_Norm"].idxmin()]
        anfis_time = float(best_row["Train_Time_Sec"])

    rec_anfis = {"Model": "ANFIS (Hybrid)", **evaluate_metrics(y_test_c, y_pred_anfis_c), "Train_Time_Sec": anfis_time}
    records.append(rec_anfis)

    # 3. Huấn luyện & đánh giá các mô hình Baseline trên cùng bộ dữ liệu
    baselines = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "SVR (RBF)": SVR(kernel="rbf", C=10.0, epsilon=0.02),
    }

    for name, reg in baselines.items():
        t0 = time.time()
        reg.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 4)

        pred_norm = reg.predict(X_test).reshape(-1)
        pred_c = inverse_temp(pred_norm, tmin, tmax)
        predictions_c[name] = pred_c
        records.append({"Model": name, **evaluate_metrics(y_test_c, pred_c), "Train_Time_Sec": elapsed})

    # Thêm MLP (mạng nơron thuần túy để so sánh trực tiếp với Neuro-Fuzzy)
    t0 = time.time()
    pred_mlp_norm = train_predict_mlp(X_train, y_train, X_test, epochs=150, lr=0.005)
    mlp_elapsed = round(time.time() - t0, 4)
    pred_mlp_c = inverse_temp(pred_mlp_norm, tmin, tmax)
    predictions_c["MLP (ANN)"] = pred_mlp_c
    records.append({"Model": "MLP (ANN)", **evaluate_metrics(y_test_c, pred_mlp_c), "Train_Time_Sec": mlp_elapsed})

    # 4. Tổng hợp bảng so sánh và lưu CSV
    comp_df = pd.DataFrame(records).sort_values("RMSE (°C)").reset_index(drop=True)
    print("\n=== BẢNG SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH TRÊN TẬP TEST (°C) ===")
    print(comp_df.to_string(index=False))

    comp_csv_path = "results/model_comparison_results.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    print(f"\n[OK] Đã xuất bảng so sánh hiệu năng: {comp_csv_path}")

    # Lưu chi tiết giá trị dự báo của tất cả mô hình ra CSV để tiện phân tích
    pred_table = pd.DataFrame({"Actual_Temp_C": y_test_c, **predictions_c})
    pred_table.to_csv("results/all_models_predictions.csv", index=False)

    # 5. Xuất các biểu đồ đánh giá & so sánh
    fig1_path = "results/figures/models_forecast_comparison.png"
    fig2_path = "results/figures/models_metrics_bar.png"
    fig3_path = "results/figures/anfis_scatter_residuals.png"

    plot_predictions_comparison(y_test_c, predictions_c, fig1_path)
    plot_metrics_bar(comp_df, fig2_path)
    plot_scatter_and_residuals(y_test_c, y_pred_anfis_c, fig3_path)

    print(f"[OK] Đã xuất biểu đồ chuỗi dự báo: {fig1_path}")
    print(f"[OK] Đã xuất biểu đồ so sánh RMSE/MAE: {fig2_path}")
    print(f"[OK] Đã xuất biểu đồ phân tán & sai số ANFIS: {fig3_path}")


if __name__ == "__main__":
    main()
