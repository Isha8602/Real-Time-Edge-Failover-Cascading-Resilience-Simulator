import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BENCHMARK_DIR = "benchmarks"
OUTPUT_DIR = "presentation_charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SCENARIO_FILES = {
    "Baseline": os.path.join(BENCHMARK_DIR, "baseline_log.csv"),
    "Single Crash": os.path.join(BENCHMARK_DIR, "single_crash_log.csv"),
    "Combo Crisis": os.path.join(BENCHMARK_DIR, "combo_crisis_log.csv"),
}

PLANS = ["Plan A (FailLite)", "Plan B (Pre-Planned)", "Plan C (CERO)"]
SHORT_PLANS = ["Plan A\n(FailLite)", "Plan B\n(Pre-Planned)", "Plan C\n(CERO)"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
})


def load_all_scenarios():
    data = {}
    summary_rows = []
    for scen_name, path in SCENARIO_FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing '{path}'. Make sure all 3 CSVs are inside '{BENCHMARK_DIR}/'.")
        df = pd.read_csv(path)
        data[scen_name] = df
        final = df.iloc[-1]
        for plan in PLANS:
            summary_rows.append({
                "Scenario": scen_name,
                "Plan": plan,
                "MTTR (ms)": round(float(final[f"{plan}_MTTR"]), 2),
                "Data Loss (%)": round(float(final[f"{plan}_Loss"]), 2),
                "Energy (J)": round(float(final[f"{plan}_Energy"]), 1),
                "Key-Task KR (%)": round(float(final[f"{plan}_KR"]), 2),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(BENCHMARK_DIR, "final_summary_table.csv"), index=False)
    return data, summary_df


def plot_grouped_bars(summary_df: pd.DataFrame):
    scenarios = list(SCENARIO_FILES.keys())
    x = np.arange(len(scenarios))
    width = 0.25

    metrics = [
        ("MTTR (ms)", "Mean Time to Recovery (MTTR)", "Recovery Time (ms)", "{:.1f}"),
        ("Data Loss (%)", "Cumulative Task Data Loss", "Dropped Tasks (%)", "{:.1f}%"),
        ("Energy (J)", "Total Cluster Energy Consumed", "Energy (Joules)", "{:.0f}"),
        ("Key-Task KR (%)", "Critical Key-Task Completion Rate", "Completion Rate (%)", "{:.1f}%"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    axes = axes.flatten()

    for ax, (col, title, ylabel, fmt) in zip(axes, metrics):
        max_val = summary_df[col].max()
        for idx, (plan, color) in enumerate(zip(PLANS, COLORS)):
            vals = [
                summary_df[(summary_df["Scenario"] == s) & (summary_df["Plan"] == plan)][col].values[0]
                for s in scenarios
            ]
            offset = (idx - 1) * width
            bars = ax.bar(x + offset, vals, width, label=plan, color=color, edgecolor="black", linewidth=0.6)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (max_val * 0.02 if max_val > 0 else 0.5),
                    fmt.format(v),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(105, max_val * 1.18) if "%" in ylabel else (max_val * 1.22 if max_val > 0 else 1.0))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="best")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "fig1_grouped_scenario_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_timeseries_grid(data: dict):
    scenarios = list(SCENARIO_FILES.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)

    for col_idx, scen in enumerate(scenarios):
        df = data[scen]
        ticks = df["Tick"]
        ax_kr = axes[0, col_idx]
        ax_loss = axes[1, col_idx]

        for plan, color in zip(PLANS, COLORS):
            ax_kr.plot(ticks, df[f"{plan}_KR"], label=plan, color=color, linewidth=2.0)
            ax_loss.plot(ticks, df[f"{plan}_Loss"], label=plan, color=color, linewidth=2.0)

        if "Arrival_Rate" in df.columns:
            surge = df.loc[df["Arrival_Rate"] > 4.0, "Tick"]
            if not surge.empty:
                for ax in (ax_kr, ax_loss):
                    ax.axvspan(surge.min(), surge.max(), color="#e74c3c", alpha=0.10, label="Surge Window")

        ax_kr.set_title(f"{scen} — Key-Task KR (%)")
        ax_kr.set_ylim(0, 105)
        ax_kr.grid(True, linestyle="--", alpha=0.4)
        if col_idx == 0:
            ax_kr.set_ylabel("Key-Task Completion (%)")
            ax_kr.legend(loc="lower left", fontsize=8.5)

        ax_loss.set_title(f"{scen} — Cumulative Data Loss (%)")
        ax_loss.set_xlabel("Simulation Time Slot (Tick)")
        ax_loss.set_ylim(bottom=0)
        ax_loss.grid(True, linestyle="--", alpha=0.4)
        if col_idx == 0:
            ax_loss.set_ylabel("Dropped Tasks (%)")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "fig2_all_scenarios_timeseries.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    scenario_data, summary = load_all_scenarios()
    print("\n=== Final Cross-Scenario Benchmark Summary ===")
    print(summary.to_string(index=False))
    p1 = plot_grouped_bars(summary)
    p2 = plot_timeseries_grid(scenario_data)
    print(f"\nGenerated 300 DPI presentation figures:\n - {p1}\n - {p2}")