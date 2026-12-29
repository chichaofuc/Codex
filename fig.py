"""Plot cycle-level SoH prediction CSVs under results/<battery>/<method>/run*/.

Usage:
    python fig.py
    python fig.py --battery CS2_38
    python fig.py --csv results/CS2_38/HHO_Combined_DualCNN/run1/predictions_cycle_ffn.csv
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_metrics(y_true, y_pred):
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2))) * 100.0
    mae = float(np.mean(np.abs(err))) * 100.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return rmse, mae, r2


def plot_prediction_csv(csv_path: Path, out_path: Path):
    df = pd.read_csv(csv_path).sort_values("Cycle").reset_index(drop=True)
    cycle = df["Cycle"].to_numpy()
    y_true = df["target"].to_numpy(dtype=np.float64)
    y_pred = df["Predicted_SoH"].to_numpy(dtype=np.float64)
    abs_err = np.abs(y_true - y_pred) * 100.0

    rmse, mae, r2 = compute_metrics(y_true, y_pred)
    battery = str(df["BatteryName"].iloc[0]) if "BatteryName" in df.columns else ""
    rel_label = f"{csv_path.parent.parent.name} / {csv_path.parent.name} / {csv_path.stem}"

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax1.plot(cycle, y_true * 100.0, label="True SoH", color="#1f77b4", linewidth=2.0)
    ax1.plot(
        cycle, y_pred * 100.0, label="Predicted SoH", color="#ff7f0e", linewidth=1.6, alpha=0.9
    )
    ax1.set_ylabel("SoH (%)")
    ax1.set_title(
        f"{battery}  |  {rel_label}\nRMSE={rmse:.2f}%   MAE={mae:.2f}pp   R²={r2:.4f}",
        fontsize=11,
    )
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="best")

    ax2.fill_between(cycle, 0, abs_err, color="#d62728", alpha=0.35, label="Absolute Error (%)")
    ax2.plot(cycle, abs_err, color="#d62728", linewidth=1.0, alpha=0.8)
    ax2.set_xlabel("Cycle")
    ax2.set_ylabel("Abs Error (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="best")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results", help="Root results directory.")
    parser.add_argument("--battery", default="CS2_38", help="Battery folder under results/.")
    parser.add_argument("--csv", default=None, help="Plot a single CSV file instead of scanning.")
    parser.add_argument("--out-dir", default=None, help="Output folder for PNGs (default: results/<battery>/figures).")
    args = parser.parse_args()

    if args.csv:
        csv_path = Path(args.csv)
        out_path = (
            Path(args.out_dir) / f"{csv_path.stem}.png"
            if args.out_dir
            else csv_path.with_suffix(".png")
        )
        plot_prediction_csv(csv_path, out_path)
        print(f"Saved: {out_path}")
        return

    battery_dir = Path(args.results_dir) / args.battery
    csv_files = sorted(battery_dir.rglob("predictions_cycle*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No predictions_cycle*.csv found under {battery_dir}")

    out_dir = Path(args.out_dir) if args.out_dir else battery_dir / "figures"
    for csv_path in csv_files:
        method_name = csv_path.parent.parent.name
        run_name = csv_path.parent.name
        out_path = out_dir / f"{method_name}_{run_name}_{csv_path.stem}.png"
        plot_prediction_csv(csv_path, out_path)
        print(f"Saved: {out_path}")

    print(f"\nDone! Generated {len(csv_files)} figures under {out_dir}")


if __name__ == "__main__":
    main()
