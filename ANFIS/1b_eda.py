"""Phan tich & truc quan hoa du lieu (EDA) - Daily Climate (Delhi).
Chay tu thu muc goc repo:  python 1b_eda.py
Dau vao : data/raw/DailyDelhiClimateTrain.csv, DailyDelhiClimateTest.csv
Dau ra  : results/figures/eda_*.png, results/eda_*.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

RAW, FIG = "data/raw/", "results/figures/"
FEATS = ["meantemp", "humidity", "wind_speed", "meanpressure"]
LABEL = {"meantemp": "Nhiệt độ (°C)", "humidity": "Độ ẩm (%)",
         "wind_speed": "Tốc độ gió (km/h)", "meanpressure": "Áp suất (hPa)"}
P_LO, P_HI = 980, 1050  # ngưỡng áp suất hợp lệ (đồng bộ với báo cáo mục 2.2.2)
os.makedirs(FIG, exist_ok=True)
os.makedirs("results", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .3})


def read(name):
    return pd.read_csv(RAW + name, parse_dates=["date"]).sort_values("date").set_index("date")


def clean_pressure(df):
    d = df.copy()
    d.loc[(d.meanpressure < P_LO) | (d.meanpressure > P_HI), "meanpressure"] = np.nan
    return d


def save(name):
    plt.tight_layout()
    plt.savefig(FIG + name, dpi=200)
    plt.close()
    print("[OK]", FIG + name)


def fmt_date(ax):
    """Trục x: nhãn theo năm, vạch nhỏ mỗi quý."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))


def main():
    tr, te = read("DailyDelhiClimateTrain.csv"), read("DailyDelhiClimateTest.csv")
    trc, tec = clean_pressure(tr), clean_pressure(te)

    # --- Kiểm tra chất lượng dữ liệu ---
    rows = []
    for n, d in [("Train", tr), ("Test", te)]:
        gaps = (d.index.to_series().diff().dropna() != pd.Timedelta(days=1)).sum()
        bad = ((d.meanpressure < P_LO) | (d.meanpressure > P_HI)).sum()
        rows.append(dict(tap=n, so_ban_ghi=len(d), thieu=int(d.isna().sum().sum()),
                         trung_ngay=int(d.index.duplicated().sum()), dut_quang=int(gaps),
                         ap_suat_bat_thuong=int(bad)))
    pd.DataFrame(rows).to_csv("results/eda_quality.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Ngày chồng lấn:", sorted(set(tr.index) & set(te.index)))

    # --- Hình 2.1: áp suất bất thường ---
    bad = tr[(tr.meanpressure < P_LO) | (tr.meanpressure > P_HI)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(tr.index, tr.meanpressure, lw=.8, color="#0B3C5D")
    ax[0].scatter(bad.index, bad.meanpressure, color="red", s=25, zorder=3, label=f"Bất thường ({len(bad)})")
    ax[0].set(title="(a) Áp suất gốc", ylabel="hPa"); ax[0].legend()
    ax[1].plot(trc.index, trc.meanpressure, lw=.8, color="#0B3C5D")
    ax[1].set(title="(b) Khoảng giá trị hợp lệ", ylabel="hPa")
    for a in ax:
        fmt_date(a)
    save("eda_pressure_outliers.png")

    # --- Hình 2.2: diễn biến theo thời gian ---
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for ax, f in zip(axes, FEATS):
        ax.plot(trc.index, trc[f], lw=.8, color="#0B3C5D", label="Train")
        ax.plot(tec.index, tec[f], lw=.9, color="#F26419", label="Test")
        ax.set_ylabel(LABEL[f])
    axes[0].legend(loc="upper left"); axes[0].set_title("Diễn biến bốn biến khí tượng theo ngày (2013–2017)")
    for a in axes:
        fmt_date(a)
    save("eda_timeseries.png")

    # --- Hình 2.3: phân phối ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, f in zip(axes.ravel(), FEATS):
        s = trc[f].dropna()
        sns.histplot(s, kde=True, bins=30, ax=ax, color="#0B3C5D")
        ax.axvline(s.mean(), ls="--", color="red")
        ax.set(xlabel=LABEL[f], title=f"{LABEL[f]} (độ lệch = {s.skew():.2f})")
    save("eda_distribution.png")

    # --- Hình 2.4 + Bảng 2.7: theo tháng ---
    m = trc.assign(month=trc.index.month)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, f in zip(axes.ravel(), FEATS):
        sns.boxplot(data=m, x="month", y=f, ax=ax, color="#9DC3E6", medianprops=dict(color="red"), fliersize=2)
        ax.set(xlabel="Tháng", ylabel=LABEL[f])
    save("eda_monthly.png")
    m.groupby("month")[FEATS].mean().round(2).to_csv("results/eda_monthly_mean.csv")

    # --- Hình 2.5: ma trận tương quan (gốc vs đã lọc) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, d, t in [(axes[0], tr, "(a) Áp suất gốc"), (axes[1], trc, "(b) Áp suất đã loại bất thường")]:
        sns.heatmap(d[FEATS].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
                    xticklabels=["Temp", "Humid", "Wind", "Press"], yticklabels=["Temp", "Humid", "Wind", "Press"])
        ax.set_title(t); ax.grid(False)
    save("eda_correlation.png")

    # --- Hình 2.6: quan hệ nhiệt độ ---
    d = trc.copy(); d["next"] = d.meantemp.shift(-1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, x, y, t in [(axes[0], "humidity", "meantemp", "(a) Nhiệt độ - Độ ẩm"),
                        (axes[1], "meanpressure", "meantemp", "(b) Nhiệt độ - Áp suất"),
                        (axes[2], "meantemp", "next", "(c) T(t) - T(t+1)")]:
        ax.scatter(d[x], d[y], s=6, alpha=.5, color="#0B3C5D"); ax.set_title(t)
        ax.set_xlabel(x); ax.set_ylabel(y)
    save("eda_scatter.png")

    # --- Thống kê mô tả + tương quan với nhãn t+1 ---
    pd.concat({"train": trc[FEATS].describe().T, "test": tec[FEATS].describe().T}).round(2) \
        .to_csv("results/eda_describe.csv")
    t8 = pd.DataFrame({"corr_voi_T(t+1)": [d[f].corr(d["next"]) for f in FEATS],
                       "autocorr_lag1": [d[f].autocorr(1) for f in FEATS]}, index=FEATS).round(3)
    t8.to_csv("results/eda_corr_next.csv"); print(t8)
    print("Skew:", trc[FEATS].skew().round(2).to_dict())
    print("Corr cleaned:\n", trc[FEATS].corr().round(2))
    print("Corr raw T-P:", round(tr.meantemp.corr(tr.meanpressure), 2))


if __name__ == "__main__":
    main()