import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from models.anfis_model import ANFIS


def load_dataset():
    """
    Nạp dữ liệu đã tiền xử lý từ data/processed/ (do 1_preprocess.py xuất ra).
    Nếu chưa có data/processed/, tự động đọc từ data/raw/ theo đúng chuẩn 4 biến của nhóm.
    """
    proc_files = [
        "data/processed/X_train.npy",
        "data/processed/y_train.npy",
        "data/processed/X_test.npy",
        "data/processed/y_test.npy",
    ]
    if all(os.path.exists(f) for f in proc_files):
        print("[INFO] Đang nạp dữ liệu sạch từ thư mục data/processed/...")
        X_train = np.load("data/processed/X_train.npy")
        y_train = np.load("data/processed/y_train.npy").reshape(-1, 1)
        X_test = np.load("data/processed/X_test.npy")
        y_test = np.load("data/processed/y_test.npy").reshape(-1, 1)
        return X_train, y_train, X_test, y_test

    raw_train = "data/raw/DailyDelhiClimateTrain.csv"
    raw_test = "data/raw/DailyDelhiClimateTest.csv"
    feats = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    if os.path.exists(raw_train) and os.path.exists(raw_test):
        print("[INFO] Chưa có data/processed/ -> Tự động tiền xử lý 4 biến từ data/raw/...")

        def _prep(path):
            df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
            df = df.drop_duplicates("date").set_index("date")
            bad = (df["meanpressure"] < 980) | (df["meanpressure"] > 1040)
            df.loc[bad, "meanpressure"] = np.nan
            df[feats] = df[feats].interpolate().bfill().ffill()
            df["target"] = df["meantemp"].shift(-1)
            return df.dropna(subset=["target"])

        train_df, test_df = _prep(raw_train), _prep(raw_test)
        scaler = MinMaxScaler().fit(train_df[feats])
        tmin, tmax = scaler.data_min_[0], scaler.data_max_[0]
        X_train = scaler.transform(train_df[feats])
        y_train = ((train_df["target"].values - tmin) / (tmax - tmin)).reshape(-1, 1)
        X_test = scaler.transform(test_df[feats])
        y_test = ((test_df["target"].values - tmin) / (tmax - tmin)).reshape(-1, 1)
        return X_train, y_train, X_test, y_test

    raise FileNotFoundError("Không tìm thấy dữ liệu trong data/processed/ hoặc data/raw/!")


def train_anfis_hybrid(X_tr_t, y_tr_t, X_te_t, y_te_t, n_mfs=2, epochs=100, lr=0.01):
    """
    Huấn luyện ANFIS bằng thuật toán Hybrid Learning:
        - Lượt đi (Forward Pass): Giải hệ phương trình tuyến tính LSE cập nhật theta.
        - Lượt về (Backward Pass): Lan truyền ngược với Adam cập nhật tham số Gaussian.
    """
    torch.manual_seed(42)
    model = ANFIS(n_inputs=X_tr_t.shape[1], n_mfs=n_mfs, mf_type="gauss")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    init_centers = model.centers.detach().numpy().copy()
    init_sigmas = model.sigmas.detach().numpy().copy()
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        # 1. Forward Pass: Regularized Least Squares Estimation (LSE)
        with torch.no_grad():
            A_tr = model.compute_design_matrix(X_tr_t)
            reg = 1e-4 * torch.eye(A_tr.shape[1], dtype=A_tr.dtype)
            model.theta = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr_t)

        # 2. Backward Pass: Gradient Descent cập nhật tham số tiền đề (centers, sigmas)
        optimizer.zero_grad()
        y_pred_tr = model(X_tr_t)
        loss_tr = criterion(y_pred_tr, y_tr_t)
        loss_tr.backward()
        optimizer.step()

        with torch.no_grad():
            loss_val = criterion(model(X_te_t), y_te_t)
            train_losses.append(loss_tr.item())
            val_losses.append(loss_val.item())

    return model, train_losses, val_losses, (init_centers, init_sigmas)


def plot_convergence_curve(train_losses, val_losses, best_mfs, best_lr, save_path):
    """Vẽ và lưu biểu đồ hội tụ lỗi (Training & Validation MSE)."""
    plt.figure(figsize=(8.5, 4.8))
    plt.plot(
        range(1, len(train_losses) + 1),
        train_losses,
        label="Training MSE",
        color="#0B3C5D",
        lw=2.2,
    )
    plt.plot(
        range(1, len(val_losses) + 1),
        val_losses,
        label="Validation MSE",
        color="#F26419",
        lw=2.0,
        linestyle="--",
    )
    plt.title(
        f"Biểu đồ hội tụ lỗi ANFIS Hybrid Learning ({best_mfs} MFs/biến, lr={best_lr})",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Epochs", fontsize=11)
    plt.ylabel("Mean Squared Error (Normalized [0, 1])", fontsize=11)
    plt.legend(fontsize=10.5)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_membership_functions(model, init_c, init_s, save_path):
    """Vẽ và lưu biểu đồ so sánh hàm liên thuộc Gaussian của Nhiệt độ trước & sau huấn luyện."""
    x_grid = np.linspace(0, 1, 250)
    n_mfs = model.n_mfs
    mf_names = ["Low", "Medium", "High"] if n_mfs == 3 else [f"MF {j+1}" for j in range(n_mfs)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for j in range(n_mfs):
        mu_init = np.exp(-0.5 * ((x_grid - init_c[0, j]) / (abs(init_s[0, j]) + 1e-5)) ** 2)
        c_final = model.centers.detach()[0, j].item()
        s_final = abs(model.sigmas.detach()[0, j].item()) + 1e-5
        mu_final = np.exp(-0.5 * ((x_grid - c_final) / s_final) ** 2)

        axes[0].plot(x_grid, mu_init, label=mf_names[j], lw=2.0)
        axes[1].plot(x_grid, mu_final, label=mf_names[j], lw=2.0)

    axes[0].set_title("Hàm liên thuộc khởi tạo (Temperature)", fontweight="bold")
    axes[1].set_title("Hàm liên thuộc sau huấn luyện (Temperature)", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Normalized Temperature [0, 1]")
        ax.set_ylabel("Membership Degree")
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    os.makedirs("results/figures", exist_ok=True)

    # 1. Nạp dữ liệu
    X_train, y_train, X_test, y_test = load_dataset()
    print(f"[INFO] Kích thước dữ liệu: X_train={X_train.shape}, X_test={X_test.shape}")
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)
    y_te_t = torch.tensor(y_test, dtype=torch.float32)

    # 2. Thử nghiệm tinh chỉnh siêu tham số (Số hàm liên thuộc & Learning rate)
    epochs = 100
    tuning_records = []
    best_val_mse = float("inf")
    best_bundle = None

    print("\n=== BẮT ĐẦU HUẤN LUỆN & TINH CHỈNH SIÊU THAM SỐ ANFIS ===")
    for n_mfs in [2, 3, 4]:
        for lr in [0.01, 0.005]:
            t0 = time.time()
            model, tr_losses, val_losses, init_params = train_anfis_hybrid(
                X_tr_t, y_tr_t, X_te_t, y_te_t, n_mfs=n_mfs, epochs=epochs, lr=lr
            )
            elapsed = round(time.time() - t0, 2)
            final_tr = tr_losses[-1]
            final_val = val_losses[-1]

            tuning_records.append(
                {
                    "MFs_per_Input": n_mfs,
                    "Total_Rules": n_mfs ** X_train.shape[1],
                    "Learning_Rate": lr,
                    "Train_MSE_Norm": round(final_tr, 6),
                    "Val_MSE_Norm": round(final_val, 6),
                    "Train_Time_Sec": elapsed,
                }
            )

            if final_val < best_val_mse:
                best_val_mse = final_val
                best_bundle = (model, tr_losses, val_losses, init_params, n_mfs, lr)

    tuning_df = pd.DataFrame(tuning_records)
    print("\n=== BẢNG KẾT QUẢ TINH CHỈNH SIÊU THAM SỐ ===")
    print(tuning_df.to_string(index=False))
    tuning_df.to_csv("results/anfis_tuning_results.csv", index=False)

    best_model, best_tr_losses, best_val_losses, (init_c, init_s), best_mfs, best_lr = best_bundle
    print(
        f"\n[OK] Cấu hình tối ưu: {best_mfs} hàm liên thuộc/biến ({best_mfs**X_train.shape[1]} luật), "
        f"lr = {best_lr}, Val MSE = {best_val_mse:.6f}"
    )

    # 3. Xuất dự đoán y_pred_anfis.npy dạng 1D (113,) khớp với y_test.npy trong 1_preprocess.py
    with torch.no_grad():
        y_pred_anfis = best_model(X_te_t).numpy().reshape(-1).astype(np.float64)

    np.save("results/y_pred_anfis.npy", y_pred_anfis)
    print(f"[OK] Đã xuất file dự đoán: results/y_pred_anfis.npy | shape={y_pred_anfis.shape}")

    # 4. Xuất biểu đồ hội tụ lỗi và biểu đồ hàm liên thuộc
    loss_fig_path = "results/figures/anfis_loss_curve.png"
    mf_fig_path = "results/figures/anfis_membership_functions.png"
    plot_convergence_curve(best_tr_losses, best_val_losses, best_mfs, best_lr, loss_fig_path)
    plot_membership_functions(best_model, init_c, init_s, mf_fig_path)
    print(f"[OK] Đã xuất biểu đồ hội tụ lỗi: {loss_fig_path}")
    print(f"[OK] Đã xuất biểu đồ hàm liên thuộc: {mf_fig_path}")


if __name__ == "__main__":
    main()