"""
Merlion 실습 종합: 전체 모델 비교 정리
- 통계 기반: IsolationForest, SpectralResidual, WindStats, DynamicBaseline, RandomCutForest
- 예측 기반: ProphetDetector, ArimaDetector, ETSDetector
- 딥러닝:   LSTMED, VAE, AutoEncoder, DAGMM
- 3개 데이터셋: EC2 CPU, Machine Temperature, NYC Taxi
"""

import json
import os
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

from merlion.utils import TimeSeries
from merlion.evaluate.anomaly import TSADMetric
from merlion.post_process.threshold import AggregateAlarms

# 통계 기반
from merlion.models.anomaly.isolation_forest import IsolationForest, IsolationForestConfig
from merlion.models.anomaly.spectral_residual import SpectralResidual, SpectralResidualConfig
from merlion.models.anomaly.windstats import WindStats, WindStatsConfig
from merlion.models.anomaly.dbl import DynamicBaseline, DynamicBaselineConfig
from merlion.models.anomaly.random_cut_forest import RandomCutForest, RandomCutForestConfig

# 예측 기반
from merlion.models.anomaly.forecast_based.prophet import ProphetDetector, ProphetDetectorConfig
from merlion.models.anomaly.forecast_based.arima import ArimaDetector, ArimaDetectorConfig
from merlion.models.anomaly.forecast_based.ets import ETSDetector, ETSDetectorConfig

# 딥러닝
from merlion.models.anomaly.lstm_ed import LSTMED, LSTMEDConfig
from merlion.models.anomaly.vae import VAE, VAEConfig
from merlion.models.anomaly.autoencoder import AutoEncoder, AutoEncoderConfig
from merlion.models.anomaly.dagmm import DAGMM, DAGMMConfig

DATA_DIR = "data/nab"

DATASETS = {
    "ec2_cpu": ("realAWSCloudwatch/ec2_cpu_utilization_fe7f93.csv", "EC2 CPU"),
    "machine_temp": ("realKnownCause/machine_temperature_system_failure.csv", "Machine Temp"),
    "nyc_taxi": ("realKnownCause/nyc_taxi.csv", "NYC Taxi"),
}


# ── 데이터 로드 ──
def download_nab_file(relative_path: str) -> str:
    local_path = os.path.join(DATA_DIR, relative_path)
    if os.path.isfile(local_path):
        return local_path
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    url = f"https://github.com/numenta/NAB/raw/master/{relative_path}"
    r = requests.get(url)
    r.raise_for_status()
    with open(local_path, "wb") as f:
        f.write(r.content)
    return local_path


def load_dataset(key: str):
    nab_path, desc = DATASETS[key]
    csv_path = download_nab_file(f"data/{nab_path}")
    label_path = download_nab_file("labels/combined_windows.json")
    with open(label_path) as f:
        label_windows = json.load(f)

    df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp").sort_index()
    val_col = df.columns[0]
    df = df[[val_col]].rename(columns={val_col: "value"})

    windows = label_windows[nab_path]
    freq = pd.infer_freq(df.index) or pd.Timedelta("5min")
    anomaly_idx = pd.DatetimeIndex([])
    for s, e in windows:
        anomaly_idx = anomaly_idx.append(pd.date_range(start=s, end=e, freq=freq))
    df["anomaly"] = df.index.isin(anomaly_idx).astype(int)

    split = int(len(df) * 0.15)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    return (
        TimeSeries.from_pd(train_df[["value"]]),
        TimeSeries.from_pd(test_df[["value"]]),
        TimeSeries.from_pd(test_df[["anomaly"]]),
        desc,
    )


# ── 모델 빌더 ──
def build_all_models():
    thr = lambda t=3.0, w=60: AggregateAlarms(alm_threshold=t, alm_window_minutes=w)
    models = {}

    # --- 통계 기반 ---
    cfg = IsolationForestConfig(); cfg.threshold = thr(4.0)
    models["IsolationForest"] = ("Statistical", IsolationForest(cfg))

    cfg = SpectralResidualConfig(local_wind_sz=41, q=1); cfg.threshold = thr(4.0)
    models["SpectralResidual"] = ("Statistical", SpectralResidual(cfg))

    cfg = WindStatsConfig(); cfg.threshold = thr()
    models["WindStats"] = ("Statistical", WindStats(cfg))

    cfg = DynamicBaselineConfig(); cfg.threshold = thr()
    models["DynamicBaseline"] = ("Statistical", DynamicBaseline(cfg))

    cfg = RandomCutForestConfig(); cfg.threshold = thr(4.0)
    models["RandomCutForest"] = ("Statistical", RandomCutForest(cfg))

    # --- 예측 기반 ---
    cfg = ProphetDetectorConfig(); cfg.threshold = thr()
    models["ProphetDetector"] = ("Forecast", ProphetDetector(cfg))

    cfg = ArimaDetectorConfig(order=(4, 1, 2)); cfg.threshold = thr()
    models["ArimaDetector"] = ("Forecast", ArimaDetector(cfg))

    cfg = ETSDetectorConfig(); cfg.threshold = thr()
    models["ETSDetector"] = ("Forecast", ETSDetector(cfg))

    # --- 딥러닝 ---
    cfg = LSTMEDConfig(num_epochs=30, sequence_len=30, hidden_size=15, batch_size=128)
    cfg.threshold = thr()
    models["LSTMED"] = ("Deep Learning", LSTMED(cfg))

    cfg = VAEConfig(num_epochs=30, sequence_len=20, latent_size=5, batch_size=256)
    cfg.threshold = thr()
    models["VAE"] = ("Deep Learning", VAE(cfg))

    cfg = AutoEncoderConfig(num_epochs=50, sequence_len=20, batch_size=256)
    cfg.threshold = thr()
    models["AutoEncoder"] = ("Deep Learning", AutoEncoder(cfg))

    cfg = DAGMMConfig(num_epochs=30, sequence_len=20, hidden_size=10, batch_size=256)
    cfg.threshold = thr()
    models["DAGMM"] = ("Deep Learning", DAGMM(cfg))

    return models


# ── 학습 & 평가 ──
def train_and_evaluate(name, category, model, train_ts, test_ts, test_labels):
    t0 = time.time()
    try:
        model.train(train_data=train_ts)
        scores = model.get_anomaly_label(time_series=test_ts)
        pred = model.get_anomaly_label(test_ts)
        p = TSADMetric.Precision.value(ground_truth=test_labels, predict=pred)
        r = TSADMetric.Recall.value(ground_truth=test_labels, predict=pred)
        f1 = TSADMetric.F1.value(ground_truth=test_labels, predict=pred)
        elapsed = time.time() - t0
        return {
            "model": name, "category": category,
            "precision": p, "recall": r, "f1": f1,
            "time": elapsed, "scores": scores,
        }
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  [FAIL] {name}: {type(e).__name__}")
        return {
            "model": name, "category": category,
            "precision": 0, "recall": 0, "f1": 0,
            "time": elapsed, "scores": None,
        }


# ── 시각화 ──
CAT_COLORS = {
    "Statistical": "#2ecc71",
    "Forecast": "#3498db",
    "Deep Learning": "#e74c3c",
}

MODEL_COLORS = {
    "IsolationForest": "#27ae60", "SpectralResidual": "#2ecc71",
    "WindStats": "#1abc9c", "DynamicBaseline": "#16a085", "RandomCutForest": "#0e6655",
    "ProphetDetector": "#2980b9", "ArimaDetector": "#3498db", "ETSDetector": "#5dade2",
    "LSTMED": "#e74c3c", "VAE": "#c0392b", "AutoEncoder": "#e67e22", "DAGMM": "#9b59b6",
}


def plot_grand_f1_chart(all_results: dict):
    """데이터셋 × 모델 F1 그룹 바 차트 (카테고리별 색상)"""
    datasets = list(all_results.keys())
    # 모델 순서: 카테고리별 그룹
    model_order = []
    for res_list in all_results.values():
        for r in res_list:
            if r["model"] not in model_order:
                model_order.append(r["model"])

    x = np.arange(len(datasets))
    n = len(model_order)
    width = 0.8 / max(n, 1)

    fig, ax = plt.subplots(figsize=(18, 7))
    for i, mname in enumerate(model_order):
        f1s = []
        cat = None
        for ds in datasets:
            match = [r for r in all_results[ds] if r["model"] == mname]
            if match:
                f1s.append(match[0]["f1"])
                cat = match[0]["category"]
            else:
                f1s.append(0)
        color = MODEL_COLORS.get(mname, "#333")
        ax.bar(x + i * width, f1s, width, label=f"{mname} ({cat})", color=color, alpha=0.85)

    ds_labels = [DATASETS[ds][1] for ds in datasets]
    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels(ds_labels, fontsize=11, fontweight="bold")
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Merlion Anomaly Detection: All Models Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/grand_comparison.png", dpi=150)
    plt.close()
    print("Saved: results/grand_comparison.png")


def plot_category_summary(summary_df: pd.DataFrame):
    """카테고리별 평균 F1 비교"""
    cat_avg = summary_df.groupby("category")[["f1", "precision", "recall"]].mean()
    cat_avg = cat_avg.reindex(["Statistical", "Forecast", "Deep Learning"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric in zip(axes, ["f1", "precision", "recall"]):
        colors = [CAT_COLORS.get(c, "#333") for c in cat_avg.index]
        bars = ax.bar(cat_avg.index, cat_avg[metric], color=colors, alpha=0.85, edgecolor="white")
        ax.set_title(f"Avg {metric.upper()} by Category", fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, cat_avg[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("results/category_summary.png", dpi=150)
    plt.close()
    print("Saved: results/category_summary.png")


def plot_time_comparison(summary_df: pd.DataFrame):
    """모델별 평균 학습+추론 시간"""
    time_avg = summary_df.groupby("model")["time"].mean().sort_values(ascending=True)
    cats = summary_df.drop_duplicates("model").set_index("model")["category"]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [CAT_COLORS.get(cats.get(m, ""), "#333") for m in time_avg.index]
    bars = ax.barh(time_avg.index, time_avg.values, color=colors, alpha=0.85)
    ax.set_xlabel("Avg Time (seconds)", fontsize=11)
    ax.set_title("Model Training + Inference Time", fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, time_avg.values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}s", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig("results/time_comparison.png", dpi=150)
    plt.close()
    print("Saved: results/time_comparison.png")


# ── 메인 ──
def main():
    dataset_keys = sys.argv[1:] if len(sys.argv) > 1 else list(DATASETS.keys())

    all_results = {}
    rows = []

    for ds_key in dataset_keys:
        train_ts, test_ts, test_labels, desc = load_dataset(ds_key)
        print(f"\n{'='*60}")
        print(f"  Dataset: {desc}")
        print(f"{'='*60}")

        models = build_all_models()
        results = []
        for name, (cat, model) in models.items():
            print(f"  [{cat:14s}] {name:22s}", end=" ", flush=True)
            r = train_and_evaluate(name, cat, model, train_ts, test_ts, test_labels)
            results.append(r)
            status = f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}" if r["scores"] else "FAILED"
            print(f"{status}  ({r['time']:.1f}s)")
            rows.append({"dataset": desc, **{k: r[k] for k in ("model", "category", "precision", "recall", "f1", "time")}})

        all_results[ds_key] = results

    # DataFrame 생성
    df = pd.DataFrame(rows)

    # 시각화
    print(f"\n{'='*60}")
    print("  Generating charts...")
    print(f"{'='*60}")
    os.makedirs("results", exist_ok=True)
    plot_grand_f1_chart(all_results)
    plot_category_summary(df)
    plot_time_comparison(df)

    # ── 종합 결과 테이블 ──
    print(f"\n{'='*95}")
    print(f"  GRAND COMPARISON: All Models x All Datasets")
    print(f"{'='*95}")
    print(f"{'Dataset':<15} {'Category':<16} {'Model':<22} {'P':>7} {'R':>7} {'F1':>7} {'Time':>7}")
    print("-" * 95)

    for ds in dataset_keys:
        desc = DATASETS[ds][1]
        ds_rows = [r for r in rows if r["dataset"] == desc]
        ds_rows.sort(key=lambda x: x["f1"], reverse=True)
        for r in ds_rows:
            marker = " *" if r["f1"] == max(x["f1"] for x in ds_rows) and r["f1"] > 0 else ""
            print(f"{r['dataset']:<15} {r['category']:<16} {r['model']:<22} "
                  f"{r['precision']:>7.3f} {r['recall']:>7.3f} {r['f1']:>7.3f} "
                  f"{r['time']:>6.1f}s{marker}")
        print()

    # ── 카테고리별 평균 ──
    print(f"{'='*60}")
    print(f"  Category Averages")
    print(f"{'='*60}")
    cat_avg = df.groupby("category")[["precision", "recall", "f1", "time"]].mean()
    for cat in ["Statistical", "Forecast", "Deep Learning"]:
        if cat in cat_avg.index:
            r = cat_avg.loc[cat]
            print(f"  {cat:<16} P={r['precision']:.3f}  R={r['recall']:.3f}  "
                  f"F1={r['f1']:.3f}  Avg Time={r['time']:.1f}s")

    # ── 데이터셋별 Best Model ──
    print(f"\n{'='*60}")
    print(f"  Best Model per Dataset")
    print(f"{'='*60}")
    for ds in dataset_keys:
        desc = DATASETS[ds][1]
        ds_rows = [r for r in rows if r["dataset"] == desc and r["f1"] > 0]
        if ds_rows:
            best = max(ds_rows, key=lambda x: x["f1"])
            print(f"  {desc:<15} -> {best['model']} ({best['category']})  F1={best['f1']:.3f}")
        else:
            print(f"  {desc:<15} -> No model detected anomalies")

    # CSV 저장
    df.to_csv("results/grand_comparison.csv", index=False)
    print(f"\nResults saved to results/grand_comparison.csv")


if __name__ == "__main__":
    main()
