# shared plotting utilities for training and evaluation.


from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pandas as pd

import config
from rl_agent.rl_env import RLEnv
from scripts.train_utils import load_results
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# consistent colors for wifi and 5g across all visualizations
WIFI_COLOR = "#3498db"
FIVEG_COLOR = "#e74c3c"


def plot_latency(records: List[Dict[str, Any]], out_path: Path, title: str = "Latency Over Time") -> None:
    xs = [r["experiment_elapsed_s"] for r in records]
    ys = [r["step_time_ms"] for r in records]
    plt.figure(figsize=(10, 4))
    plt.plot(xs, ys, linewidth=1.0)
    plt.title(title)
    plt.xlabel("Elapsed (s)")
    plt.ylabel("Latency (ms)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_decision_time_over_time(
    records: List[Dict[str, Any]],
    out_path: Path,
    time_key,
    time_label,
    title: str = "Training Decision Time Over Time",
    reset_threshold_ms: float = 1000.0,
) -> None:
    rows = [
        r for r in records
        if r.get(time_key) is not None and r.get("experiment_elapsed_s") is not None
    ]
    if not rows:
        return

    xs = [float(r["experiment_elapsed_s"]) for r in rows]
    ys = [float(r[time_key]) for r in rows]

    inference_x = [x for x, y in zip(xs, ys) if y < reset_threshold_ms]
    inference_y = [y for y in ys if y < reset_threshold_ms]
    reset_x     = [x for x, y in zip(xs, ys) if y >= reset_threshold_ms]
    reset_y     = [y for y in ys if y >= reset_threshold_ms]

    import statistics
    fig, axes = plt.subplots(2, 1, figsize=(12, 7),
                             gridspec_kw={"height_ratios": [1, 2]})

    # Top: episode reset waits
    ax_top = axes[0]
    if reset_x:
        ax_top.bar(reset_x, reset_y, width=8, color="#E57373", alpha=0.8,
                   label="Episode reset (PMF cache wait)")
        ax_top.axhline(statistics.mean(reset_y), color="#B71C1C", linestyle="--",
                       linewidth=1.0, label="mean %.0fms" % statistics.mean(reset_y))
    ax_top.set_ylabel("Reset wait (ms)")
    ax_top.set_title("Episode Reset Wait  (scenario change + PMF cache refill)")
    ax_top.legend(fontsize=8)
    ax_top.grid(alpha=0.3)

    # Bottom: inference decision time
    ax_bot = axes[1]
    if inference_x:
        ax_bot.scatter(inference_x, inference_y, s=1.5, alpha=0.4,
                       color="#1565C0", label="Inference step")
        p50 = statistics.median(inference_y)
        p95 = sorted(inference_y)[int(len(inference_y) * 0.95)]
        ax_bot.axhline(p50, color="#0D47A1", linestyle="--", linewidth=1.0,
                       label="median %.1fms" % p50)
        ax_bot.axhline(p95, color="#1976D2", linestyle=":", linewidth=1.0,
                       label="p95 %.1fms" % p95)
    ax_bot.set_ylabel(time_label)
    ax_bot.set_xlabel("Elapsed (s)")
    ax_bot.set_title("Agent Inference Time  (pure neural network decision)")
    ax_bot.legend(fontsize=8)
    ax_bot.grid(alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_decision_time_histogram(
    records: List[Dict[str, Any]],
    out_path: Path,
    time_key,
    time_label,
    title: str = "Decision Time Distribution",
    reset_threshold_ms: float = 1000.0,
) -> None:
    vals = [
        float(r[time_key])
        for r in records
        if r.get(time_key) is not None
        and float(r[time_key]) < reset_threshold_ms
    ]
    if not vals:
        return

    import statistics
    p50 = statistics.median(vals)
    p95 = sorted(vals)[int(len(vals) * 0.95)]
    p99 = sorted(vals)[int(len(vals) * 0.99)]

    # clip x-axis to p99.9 so the distribution is readable
    x_max = min(sorted(vals)[int(len(vals) * 0.999)], reset_threshold_ms - 1)
    display_vals = [v for v in vals if v <= x_max]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(display_vals, bins=min(60, max(10, len(display_vals) // 20)),
            color="#1565C0", edgecolor="white", alpha=0.85, range=(0, x_max))
    ax.axvline(p50, color="#E53935", linestyle="--", linewidth=1.2,
               label="median %.1fms" % p50)
    ax.axvline(p95, color="#FB8C00", linestyle="--", linewidth=1.2,
               label="p95 %.1fms" % p95)
    ax.axvline(p99, color="#43A047", linestyle="--", linewidth=1.2,
               label="p99 %.1fms" % p99)
    ax.set_xlim(0, x_max)
    ax.set_title("%s  (episode resets excluded)" % title)
    ax.set_xlabel(time_label)
    ax.set_ylabel("Count")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ratio(records: List[Dict[str, Any]], out_path: Path) -> None:
    ok_records = [r for r in records if r.get("ok", True)]
    if not ok_records:
        return
    xs = [r["experiment_elapsed_s"] for r in ok_records]
    wifi = [r["wifi_ratio"] for r in ok_records]
    fiveg = [r["fiveg_ratio"] for r in ok_records]
    plt.figure(figsize=(10, 4))
    plt.plot(xs, wifi, label="WiFi ratio", linewidth=1.0, color=WIFI_COLOR)
    plt.plot(xs, fiveg, label="5G ratio", linewidth=1.0, color=FIVEG_COLOR)
    plt.ylim(-0.05, 1.05)
    plt.title("Decision Ratios Over Time")
    plt.xlabel("Elapsed (s)")
    plt.ylabel("Ratio")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_eval_timeline_reward_action(records: List[Dict[str, Any]], out_path: Path) -> None:

    ok = [r for r in records if r.get("ok", True) and r.get("reward") is not None]
    if not ok:
        return

    steps  = list(range(1, len(ok) + 1))
    reward = [float(r["reward"]) for r in ok]
    ratio  = [float(r["wifi_ratio"]) for r in ok if r.get("wifi_ratio") is not None]

    # detect scenario boundaries from scenario_label changes
    boundaries = []
    labels = []
    prev_label = None
    for i, r in enumerate(ok):
        lbl = r.get("scenario_label")
        if lbl and lbl != prev_label:
            boundaries.append(i + 1)
            labels.append(lbl)
            prev_label = lbl

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    # Panel 1: reward
    ax = axes[0]
    ax.plot(steps, reward, color="#1565C0", linewidth=0.8, alpha=0.7)
    ax.axhline(0, color="green", linewidth=0.8, linestyle="--", alpha=0.5, label="Optimal")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("Reward (per step)")
    ax.set_title("Reward Over Evaluation Steps")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: WiFi ratio
    ax = axes[1]
    if ratio:
        ax.plot(steps[:len(ratio)], ratio, color="#9C27B0", linewidth=0.8, alpha=0.8)
    ax.axhline(0.5, color="grey", linewidth=0.8, linestyle="--", alpha=0.5, label="50/50")
    for i, (b, lbl) in enumerate(zip(boundaries, labels)):
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
        ax.text(b + 0.5, 0.02, lbl, fontsize=5, rotation=90, color="grey",
                va="bottom", ha="left", clip_on=True)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("WiFi ratio")
    ax.set_xlabel("Step")
    ax.set_title("Agent Action (WiFi Ratio) Over Evaluation Steps")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Evaluation Timeline", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eval_timeline_conditions_action(records: List[Dict[str, Any]], out_path: Path) -> None:

    ok = [r for r in records if r.get("ok", True) and r.get("reward") is not None]
    if not ok:
        return

    steps  = list(range(1, len(ok) + 1))
    ratio  = [float(r["wifi_ratio"]) for r in ok if r.get("wifi_ratio") is not None]
    wifi_rtt  = [float(r["wifi_rtt_ms"])  if r.get("wifi_rtt_ms")  is not None else None for r in ok]
    fiveg_rtt = [float(r["fiveg_rtt_ms"]) if r.get("fiveg_rtt_ms") is not None else None for r in ok]
    wifi_plr  = [float(r["wifi_plr"]) * 100  if r.get("wifi_plr")  is not None else None for r in ok]
    fiveg_plr = [float(r["fiveg_plr"]) * 100 if r.get("fiveg_plr") is not None else None for r in ok]

    # detect scenario boundaries from scenario_label changes
    boundaries = []
    labels = []
    prev_label = None
    for i, r in enumerate(ok):
        lbl = r.get("scenario_label")
        if lbl and lbl != prev_label:
            boundaries.append(i + 1)
            labels.append(lbl)
            prev_label = lbl

    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)

    def _plot_series(ax, xs, ys, color, label):
        pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if pairs:
            px, py = zip(*pairs)
            ax.plot(px, py, color=color, linewidth=0.9, alpha=0.8, label=label)

    WIFI = "#2196F3"
    G5   = "#FF5722"

    ax = axes[0]
    _plot_series(ax, steps, wifi_rtt,  WIFI, "WiFi RTT")
    _plot_series(ax, steps, fiveg_rtt, G5,   "5G RTT")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("RTT (ms)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    _plot_series(ax, steps, wifi_plr,  WIFI, "WiFi PLR")
    _plot_series(ax, steps, fiveg_plr, G5,   "5G PLR")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("PLR (%)")
    ax.set_xlabel("Step")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.0f%%" % v))

    ax = axes[2]
    if ratio:
        ax.plot(steps[:len(ratio)], ratio, color="#9C27B0", linewidth=0.8, alpha=0.8)
    ax.axhline(0.5, color="grey", linewidth=0.8, linestyle="--", alpha=0.5, label="50/50")
    for i, (b, lbl) in enumerate(zip(boundaries, labels)):
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
        ax.text(b + 0.5, 0.02, lbl, fontsize=5, rotation=90, color="grey",
                va="bottom", ha="left", clip_on=True)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("WiFi ratio")
    ax.set_xlabel("Step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bytes_sent(records: List[Dict[str, Any]], out_path: Path) -> None:
    ok = [r for r in records if r.get("ok", True)]
    if not ok:
        return

    steps = list(range(1, len(ok) + 1))
    bytes_sent_fifo = np.array([float(r["delta_bytes_sent_fifo"])  if r.get("delta_bytes_sent_fifo")  is not None else None for r in ok]).cumsum()
    bytes_sent_wifi = np.array([float(r["delta_bytes_sent_wifi"]) if r.get("delta_bytes_sent_wifi") is not None else None for r in ok]).cumsum()
    bytes_sent_fiveg = np.array([float(r["delta_bytes_sent_fiveg"])  if r.get("delta_bytes_sent_fiveg")  is not None else None for r in ok]).cumsum()

    boundaries = []
    labels = []
    prev_label = None
    for i, r in enumerate(ok):
        lbl = r.get("scenario_label")
        if lbl and lbl != prev_label:
            boundaries.append(i + 1)
            labels.append(lbl)
            prev_label = lbl

    FIFO_COLOR = "#29CF42"

    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)

    def _plot_series(ax, xs, ys, color, label):
        pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if pairs:
            px, py = zip(*pairs)
            ax.plot(px, py, color=color, linewidth=0.9, alpha=0.8, label=label)

    ax = axes[0]
    _plot_series(ax, steps, bytes_sent_fifo,  FIFO_COLOR, "MPQUIC input FIFO")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("Bytes sent")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    _plot_series(ax, steps, bytes_sent_wifi,  WIFI_COLOR, "WiFi interface")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("Bytes sent")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    _plot_series(ax, steps, bytes_sent_fiveg,  FIVEG_COLOR, "5G interface")
    for i, (b, lbl) in enumerate(zip(boundaries, labels)):
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
        ax.text(b + 0.5, 0.1, lbl, fontsize=5, rotation=90, color="grey",
                va="bottom", ha="left", clip_on=True, transform=ax.get_xaxis_transform())
    ax.set_ylabel("Bytes sent")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax.set_xlabel("Step")

    fig.suptitle("Total bytes sent", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bitrate_sent(records: List[Dict[str, Any]], out_path: Path) -> None:
    ok = [r for r in records if r.get("ok", True)]
    if not ok:
        return

    window_s = np.array([float(r["delta_time_monotonic"]) if r.get("delta_time_monotonic") is not None else None for r in ok])

    def delta_bytes_to_bitrate(arr):
        return (arr / window_s) * 8 / 1_000_000

    delta_bytes_sent_fifo = np.array([float(r["delta_bytes_sent_fifo"])  if r.get("delta_bytes_sent_fifo")  is not None else None for r in ok])
    delta_bytes_sent_wifi = np.array([float(r["delta_bytes_sent_wifi"]) if r.get("delta_bytes_sent_wifi") is not None else None for r in ok])
    delta_bytes_sent_fiveg = np.array([float(r["delta_bytes_sent_fiveg"])  if r.get("delta_bytes_sent_fiveg")  is not None else None for r in ok])

    bitrate_fifo = delta_bytes_to_bitrate(delta_bytes_sent_fifo)
    bitrate_wifi = delta_bytes_to_bitrate(delta_bytes_sent_wifi)
    bitrate_fiveg = delta_bytes_to_bitrate(delta_bytes_sent_fiveg)

    steps = list(range(1, len(ok) + 1))
    boundaries = []
    labels = []
    prev_label = None
    for i, r in enumerate(ok):
        lbl = r.get("scenario_label")
        if lbl and lbl != prev_label:
            boundaries.append(i + 1)
            labels.append(lbl)
            prev_label = lbl

    FIFO_COLOR = "#29CF42"

    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)

    def _plot_series(ax, xs, ys, color, label):
        pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if pairs:
            px, py = zip(*pairs)
            ax.plot(px, py, color=color, linewidth=0.9, alpha=0.8, label=label)

    ax = axes[0]
    _plot_series(ax, steps, bitrate_fifo,  FIFO_COLOR, "MPQUIC input FIFO")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("Bitrate [Mbps]")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    _plot_series(ax, steps, bitrate_wifi,  WIFI_COLOR, "WiFi interface")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("Bitrate [Mbps]")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    _plot_series(ax, steps, bitrate_fiveg,  FIVEG_COLOR, "5G interface")
    for i, (b, lbl) in enumerate(zip(boundaries, labels)):
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
        ax.text(b + 0.5, 0.1, lbl, fontsize=5, rotation=90, color="grey",
                va="bottom", ha="left", clip_on=True, transform=ax.get_xaxis_transform())
    ax.set_ylabel("Bitrate [Mbps]")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax.set_xlabel("Step")

    fig.suptitle("Bitrate across steps", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eval_network_conditions(records: List[Dict[str, Any]], out_path: Path) -> None:
    ok = [r for r in records if r.get("ok", True)]
    if not ok:
        return

    steps     = list(range(1, len(ok) + 1))
    wifi_rtt  = [float(r["wifi_rtt_ms"])  if r.get("wifi_rtt_ms")  is not None else None for r in ok]
    fiveg_rtt = [float(r["fiveg_rtt_ms"]) if r.get("fiveg_rtt_ms") is not None else None for r in ok]
    wifi_plr  = [float(r["wifi_plr"]) * 100  if r.get("wifi_plr")  is not None else None for r in ok]
    fiveg_plr = [float(r["fiveg_plr"]) * 100 if r.get("fiveg_plr") is not None else None for r in ok]

    boundaries = []
    prev_label = None
    for i, r in enumerate(ok):
        lbl = r.get("scenario_label")
        if lbl and lbl != prev_label:
            boundaries.append(i + 1)
            prev_label = lbl

    WIFI = "#2196F3"
    G5   = "#FF5722"

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    def _plot_series(ax, xs, ys, color, label):
        pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if pairs:
            px, py = zip(*pairs)
            ax.plot(px, py, color=color, linewidth=0.9, alpha=0.8, label=label)

    ax = axes[0]
    _plot_series(ax, steps, wifi_rtt,  WIFI, "WiFi RTT")
    _plot_series(ax, steps, fiveg_rtt, G5,   "5G RTT")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("RTT (ms)")
    ax.set_title("Actual Path RTT During Evaluation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    _plot_series(ax, steps, wifi_plr,  WIFI, "WiFi PLR")
    _plot_series(ax, steps, fiveg_plr, G5,   "5G PLR")
    for b in boundaries:
        ax.axvline(b, color="grey", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("PLR (%)")
    ax.set_xlabel("Step")
    ax.set_title("Actual Packet Loss Rate During Evaluation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.0f%%" % v))

    fig.suptitle("Network Conditions During Evaluation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_network_distribution(records: List[Dict[str, Any]], out_path: Path) -> None:
    """Pie chart: WiFi vs 5G traffic split (from agent decisions)."""
    ok = [r for r in records if r.get("ok", True)]
    wifi_ratios = [r["wifi_ratio"] for r in ok if r.get("wifi_ratio") is not None]
    fiveg_ratios = [r["fiveg_ratio"] for r in ok if r.get("fiveg_ratio") is not None]
    if not wifi_ratios and not fiveg_ratios:
        return

    wifi_pct = sum(wifi_ratios) / len(wifi_ratios) * 100 if wifi_ratios else 0
    fiveg_pct = sum(fiveg_ratios) / len(fiveg_ratios) * 100 if fiveg_ratios else 0
    total = wifi_pct + fiveg_pct
    if total == 0:
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    sizes = [wifi_pct, fiveg_pct]
    labels = ["WiFi", "5G"]
    colors = [WIFI_COLOR, FIVEG_COLOR]
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1),
    )
    ax.set_title("Network Distribution (WiFi vs 5G)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reward(rows: List[Dict[str, Any]], out_path: Path) -> None:
    xs = [r["iteration"] for r in rows]
    ys = [r["episode_reward_mean"] for r in rows]
    ymin = [r["episode_reward_min"] for r in rows]
    ymax = [r["episode_reward_max"] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.plot(xs, ys, label="reward mean", linewidth=1.2)
    if all(v is not None for v in ymin) and all(v is not None for v in ymax):
        plt.fill_between(xs, ymin, ymax, alpha=0.15, label="min/max range")
    plt.title("Training Reward Curve")
    plt.xlabel("Iteration")
    plt.ylabel("Episode Reward")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_iter_time(rows: List[Dict[str, Any]], out_path: Path) -> None:
    xs = [r["iteration"] for r in rows]
    ys = [r["iteration_time_s"] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.plot(xs, ys, linewidth=1.2)
    plt.title("Iteration Time")
    plt.xlabel("Iteration")
    plt.ylabel("Seconds")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_total_reward_per_episode(episode_rows: List[Dict[str, Any]], out_path: Path) -> None:
    xs = [r["episode_index"] for r in episode_rows]
    ys = [r["episode_reward_total"] for r in episode_rows]
    plt.figure(figsize=(10, 4))
    plt.plot(xs, ys, linewidth=1.0)
    plt.title("Total Reward Per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


WIFI_COLOR = "#3498db"
FIVEG_COLOR = "#e74c3c"


def plot_rtt_conditions(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """WiFi/5G mean RTT per iteration with min/max shading."""
    xs = [r["iteration"] for r in rows if r.get("wifi_rtt_ms_mean") is not None]
    if not xs:
        return
    filtered = [r for r in rows if r.get("wifi_rtt_ms_mean") is not None]
    wifi_mean = [r["wifi_rtt_ms_mean"] for r in filtered]
    wifi_min = [r.get("wifi_rtt_ms_min") for r in filtered]
    wifi_max = [r.get("wifi_rtt_ms_max") for r in filtered]
    fiveg_mean = [r.get("fiveg_rtt_ms_mean") for r in filtered]
    fiveg_min = [r.get("fiveg_rtt_ms_min") for r in filtered]
    fiveg_max = [r.get("fiveg_rtt_ms_max") for r in filtered]

    plt.figure(figsize=(10, 4))
    plt.plot(xs, wifi_mean, label="WiFi RTT mean", linewidth=1.2, color=WIFI_COLOR)
    if all(v is not None for v in wifi_min) and all(v is not None for v in wifi_max):
        plt.fill_between(xs, wifi_min, wifi_max, alpha=0.12, color=WIFI_COLOR)
    if all(v is not None for v in fiveg_mean):
        plt.plot(xs, fiveg_mean, label="5G RTT mean", linewidth=1.2, color=FIVEG_COLOR)
        if all(v is not None for v in fiveg_min) and all(v is not None for v in fiveg_max):
            plt.fill_between(xs, fiveg_min, fiveg_max, alpha=0.12, color=FIVEG_COLOR)
    plt.title("Network RTT Conditions Per Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("RTT (ms)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_plr_conditions(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """WiFi/5G PLR per iteration."""
    xs = [r["iteration"] for r in rows if r.get("wifi_plr_mean") is not None]
    if not xs:
        return
    filtered = [r for r in rows if r.get("wifi_plr_mean") is not None]
    wifi_plr = [r["wifi_plr_mean"] for r in filtered]
    fiveg_plr = [r.get("fiveg_plr_mean") for r in filtered]

    plt.figure(figsize=(10, 4))
    plt.plot(xs, wifi_plr, label="WiFi PLR", linewidth=1.2, color=WIFI_COLOR)
    if all(v is not None for v in fiveg_plr):
        plt.plot(xs, fiveg_plr, label="5G PLR", linewidth=1.2, color=FIVEG_COLOR)
    plt.title("Packet Loss Rate Per Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("PLR")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_action_stats(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """WiFi ratio mean with +/- std band per iteration."""
    xs = [r["iteration"] for r in rows if r.get("wifi_ratio_mean") is not None]
    if not xs:
        return
    filtered = [r for r in rows if r.get("wifi_ratio_mean") is not None]
    means = [r["wifi_ratio_mean"] for r in filtered]
    stds = [r.get("wifi_ratio_std", 0.0) or 0.0 for r in filtered]
    lo = [m - s for m, s in zip(means, stds)]
    hi = [m + s for m, s in zip(means, stds)]

    plt.figure(figsize=(10, 4))
    plt.plot(xs, means, label="wifi_ratio mean", linewidth=1.2)
    plt.fill_between(xs, lo, hi, alpha=0.15, label="+/- std")
    plt.ylim(-0.05, 1.05)
    plt.title("Action Distribution Per Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("WiFi ratio")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_reward_components(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Per-iteration reward component means (rtt_term, plr_term, stability_term)."""
    xs = [r["iteration"] for r in rows if r.get("rtt_term_mean") is not None]
    if not xs:
        return
    filtered = [r for r in rows if r.get("rtt_term_mean") is not None]
    rtt = [r["rtt_term_mean"] for r in filtered]
    plr = [r.get("plr_term_mean") for r in filtered]
    stab = [r.get("stability_term_mean") for r in filtered]

    plt.figure(figsize=(10, 4))
    plt.plot(xs, rtt, label="rtt_term", linewidth=1.2)
    if all(v is not None for v in plr):
        plt.plot(xs, plr, label="plr_term", linewidth=1.2)
    if all(v is not None for v in stab):
        plt.plot(xs, stab, label="stability_term", linewidth=1.2)
    plt.title("Reward Components Per Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Mean term value")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_observation_age(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Observation age (mean/max) per iteration -- data freshness indicator."""
    xs = [r["iteration"] for r in rows if r.get("observation_age_ms_mean") is not None]
    if not xs:
        return
    filtered = [r for r in rows if r.get("observation_age_ms_mean") is not None]
    means = [r["observation_age_ms_mean"] for r in filtered]
    maxes = [r.get("observation_age_ms_max") for r in filtered]

    plt.figure(figsize=(10, 4))
    plt.plot(xs, means, label="mean obs age", linewidth=1.2)
    if all(v is not None for v in maxes):
        plt.plot(xs, maxes, label="max obs age", linewidth=1.0, alpha=0.6)
    plt.title("Observation Age Per Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Observation age (ms)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# scenario-aware plots (only useful with --with-scenarios)


def plot_reward_by_traffic_class(episode_rows: List[Dict[str, Any]], out_path: Path) -> None:
    labeled = [r for r in episode_rows if r.get("traffic_class")]
    if not labeled:
        return

    groups: Dict[str, List[float]] = {}
    for r in labeled:
        tc = r["traffic_class"]
        rew = r.get("episode_reward_total")
        if rew is not None:
            groups.setdefault(tc, []).append(rew)
    if not groups:
        return

    order = [c for c in ("control", "bulk", "bursty") if c in groups]
    order += sorted(set(groups.keys()) - set(order))
    data = [groups[c] for c in order]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"control": "#2ecc71", "bulk": "#e67e22", "bursty": "#9b59b6"}
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=True)
    for patch, label in zip(bp["boxes"], order):
        patch.set_facecolor(colors.get(label, "#aec7e8"))
    ax.set_xticklabels(order, fontsize=10)
    ax.set_title("Episode Reward by Traffic Class")
    ax.set_ylabel("Episode reward (total)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scenario_distribution(episode_rows: List[Dict[str, Any]], out_path: Path) -> None:
    labeled = [r for r in episode_rows if r.get("scenario_label")]
    if not labeled:
        return

    counts: Dict[str, int] = {}
    for r in labeled:
        lbl = r["scenario_label"]
        counts[lbl] = counts.get(lbl, 0) + 1

    labels = sorted(counts.keys())
    values = [counts[l] for l in labels]

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.5), 5))
    ax.bar(range(len(labels)), values, color="#5dade2", edgecolor="white")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_title("Scenario Sampling Distribution")
    ax.set_ylabel("Episode count")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reward_by_scenario(episode_rows: List[Dict[str, Any]], out_path: Path) -> None:
    labeled = [r for r in episode_rows if r.get("scenario_label") and r.get("episode_reward_total") is not None]
    if not labeled:
        return

    groups_total: Dict[str, List[float]] = {}
    groups_per_step: Dict[str, List[float]] = {}
    for r in labeled:
        lbl = r["scenario_label"]
        groups_total.setdefault(lbl, []).append(r["episode_reward_total"])
        steps = r.get("steps_total") or 1
        groups_per_step.setdefault(lbl, []).append(r["episode_reward_total"] / steps)

    labels = sorted(groups_total.keys())

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(max(18, len(labels) * 0.75), 6))

    # linear panel — total episode reward
    data_total = [groups_total[l] for l in labels]
    bp = ax_lin.boxplot(data_total, patch_artist=True, showmeans=True, meanline=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#a9dfbf")
    ax_lin.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax_lin.set_ylabel("Total episode reward")
    ax_lin.set_title("Episode Reward by Scenario (linear)")
    ax_lin.grid(alpha=0.3, axis="y")

    # symlog panel 
    data_per_step = [groups_per_step[l] for l in labels]
    bp2 = ax_log.boxplot(data_per_step, patch_artist=True, showmeans=True, meanline=True)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#a9dfbf")
    ax_log.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax_log.set_ylabel("Reward per step")
    ax_log.set_title("Reward/step by Scenario (symlog)")
    ax_log.set_yscale("symlog", linthresh=0.01)
    ax_log.axhline(-0.1, color="crimson", linestyle="--", linewidth=1.2, label="target: −0.1/step")
    ax_log.legend(fontsize=8)
    ax_log.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_action_by_scenario(episode_rows: List[Dict[str, Any]], out_path: Path) -> None:
    labeled = [r for r in episode_rows if r.get("scenario_label") and r.get("wifi_ratio_mean") is not None]
    if not labeled:
        return

    groups: Dict[str, List[float]] = {}
    for r in labeled:
        groups.setdefault(r["scenario_label"], []).append(r["wifi_ratio_mean"])

    labels = sorted(groups.keys())
    data = [groups[l] for l in labels]

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.5), 6))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#f9e79f")
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("WiFi Ratio by Scenario")
    ax.set_ylabel("Mean wifi_ratio per episode")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reward_heatmap(episode_rows: List[Dict[str, Any]], out_path: Path) -> None:

    labeled = [r for r in episode_rows if r.get("scenario_label") and r.get("iteration") is not None]
    if not labeled:
        return

    scenarios = sorted(set(r["scenario_label"] for r in labeled))
    max_iter = max(r["iteration"] for r in labeled)
    n_bins = min(10, max_iter)
    if n_bins < 2:
        return
    bin_size = max_iter / n_bins
    grid = np.full((len(scenarios), n_bins), np.nan)
    counts = np.zeros((len(scenarios), n_bins), dtype=int)
    scen_idx = {s: i for i, s in enumerate(scenarios)}

    for r in labeled:
        si = scen_idx[r["scenario_label"]]
        bi = min(int((r["iteration"] - 1) / bin_size), n_bins - 1)
        rew = r.get("episode_reward_total")
        if rew is not None:
            if np.isnan(grid[si, bi]):
                grid[si, bi] = 0.0
            grid[si, bi] += rew
            counts[si, bi] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        grid = np.where(counts > 0, grid / counts, np.nan)

    fig, ax = plt.subplots(figsize=(max(10, n_bins), max(8, len(scenarios) * 0.35)))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", interpolation="nearest")
    ax.set_yticks(range(len(scenarios)))
    ax.set_yticklabels(scenarios, fontsize=7)
    bin_labels = [f"{int(i * bin_size + 1)}-{int((i + 1) * bin_size)}" for i in range(n_bins)]
    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(bin_labels, fontsize=8)
    ax.set_xlabel("Iteration range")
    ax.set_title("Mean Reward by Scenario Over Training")
    fig.colorbar(im, ax=ax, label="Mean episode reward")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_rtt_by_traffic_class(step_records: List[Dict[str, Any]], out_path: Path) -> None:

    labeled = [r for r in step_records if r.get("traffic_class") and r.get("wifi_rtt_ms") is not None]
    if not labeled:
        return

    order = [c for c in ("control", "bulk", "bursty") if any(r["traffic_class"] == c for r in labeled)]
    if not order:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, (path_label, key, color) in zip(
        axes, [("WiFi RTT", "wifi_rtt_ms", WIFI_COLOR), ("5G RTT", "fiveg_rtt_ms", FIVEG_COLOR)]
    ):
        data = []
        for tc in order:
            vals = [r[key] for r in labeled if r["traffic_class"] == tc and r.get(key) is not None]
            data.append(vals)
        bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        ax.set_xticklabels(order)
        ax.set_title(path_label)
        ax.set_ylabel("RTT (ms)")
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("RTT Distribution by Traffic Class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_plr_by_traffic_class(step_records: List[Dict[str, Any]], out_path: Path) -> None:
    labeled = [r for r in step_records if r.get("traffic_class") and r.get("wifi_plr") is not None]
    if not labeled:
        return

    order = [c for c in ("control", "bulk", "bursty") if any(r["traffic_class"] == c for r in labeled)]
    if not order:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, (path_label, key, color) in zip(
        axes, [("WiFi PLR", "wifi_plr", WIFI_COLOR), ("5G PLR", "fiveg_plr", FIVEG_COLOR)]
    ):
        data = []
        for tc in order:
            vals = [r[key] for r in labeled if r["traffic_class"] == tc and r.get(key) is not None]
            data.append(vals)
        bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanline=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.5)
        ax.set_xticklabels(order)
        ax.set_title(path_label)
        ax.set_ylabel("PLR")
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Packet Loss Distribution by Traffic Class")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_action_trajectory(step_records: List[Dict[str, Any]], out_path: Path,
                           max_episodes: int = 12) -> None:

    if not step_records:
        return

    ep_indices = sorted(set(r.get("episode_idx") for r in step_records if r.get("episode_idx") is not None))
    if not ep_indices:
        return
    selected = ep_indices[-max_episodes:]
    episodes: Dict[int, List[Dict[str, Any]]] = {}
    for r in step_records:
        eidx = r.get("episode_idx")
        if eidx in selected:
            episodes.setdefault(eidx, []).append(r)

    ncols = min(4, len(selected))
    nrows = (len(selected) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)

    for idx, ep_idx in enumerate(selected):
        ax = axes[idx // ncols][idx % ncols]
        steps = sorted(episodes[ep_idx], key=lambda r: r.get("step_in_episode", 0))
        xs = [s.get("step_in_episode", i) for i, s in enumerate(steps)]
        wr = [s.get("wifi_ratio", 0.5) for s in steps]
        label = steps[0].get("scenario_label", "")
        ax.plot(xs, wr, linewidth=1.0, color=WIFI_COLOR)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"ep{ep_idx}: {label[:25]}", fontsize=7)
        ax.set_xlabel("step", fontsize=7)
        ax.grid(alpha=0.3)

    for idx in range(len(selected), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle("WiFi Ratio Trajectory (Recent Episodes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_network_quality_dashboard(
    rows: List[Dict[str, Any]],
    out_path: Path,
    step_records: List[Dict[str, Any]] = None,
) -> None:
    filtered = [r for r in rows if r.get("wifi_rtt_ms_mean") is not None]
    if not filtered:
        return

    xs = [r["iteration"] for r in filtered]

    def _f(key):
        return [r.get(key) for r in filtered]

    wifi_rtt_mean  = _f("wifi_rtt_ms_mean")
    wifi_rtt_min   = _f("wifi_rtt_ms_min")
    wifi_rtt_max   = _f("wifi_rtt_ms_max")
    fiveg_rtt_mean = _f("fiveg_rtt_ms_mean")
    fiveg_rtt_min  = _f("fiveg_rtt_ms_min")
    fiveg_rtt_max  = _f("fiveg_rtt_ms_max")
    wifi_plr       = [v * 100 if v is not None else None for v in _f("wifi_plr_mean")]
    fiveg_plr      = [v * 100 if v is not None else None for v in _f("fiveg_plr_mean")]
    weighted_rtt   = _f("weighted_rtt_ms_mean")
    weighted_plr   = [v * 100 if v is not None else None for v in _f("weighted_plr_mean")]
    wifi_ratio     = _f("wifi_ratio_mean")
    wifi_ratio_std = _f("wifi_ratio_std")

    WIFI  = "#2196F3"
    G5    = "#FF5722"
    WGT   = "#4CAF50"
    ACT   = "#9C27B0"

    fig, axs = plt.subplots(4, 1, figsize=(13, 14), sharex=True)

    # --- Panel 1: RTT ---
    ax = axs[0]
    ax.plot(xs, wifi_rtt_mean, color=WIFI, linewidth=1.5, label="WiFi RTT mean")
    if all(v is not None for v in wifi_rtt_min + wifi_rtt_max):
        ax.fill_between(xs, wifi_rtt_min, wifi_rtt_max, alpha=0.15, color=WIFI,
                        label="WiFi RTT min–max")
    ax.plot(xs, fiveg_rtt_mean, color=G5, linewidth=1.5, label="5G RTT mean")
    if all(v is not None for v in fiveg_rtt_min + fiveg_rtt_max):
        ax.fill_between(xs, fiveg_rtt_min, fiveg_rtt_max, alpha=0.15, color=G5,
                        label="5G RTT min–max")
    ax.set_ylabel("RTT (ms)")
    ax.set_title("Actual RTT per Iteration")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # --- Panel 2: PLR ---
    ax = axs[1]
    wifi_plr_clean  = [v for v in wifi_plr  if v is not None]
    fiveg_plr_clean = [v for v in fiveg_plr if v is not None]
    xs_plr_w = [x for x, v in zip(xs, wifi_plr)  if v is not None]
    xs_plr_f = [x for x, v in zip(xs, fiveg_plr) if v is not None]
    ax.plot(xs_plr_w, wifi_plr_clean,  color=WIFI, linewidth=1.5, label="WiFi PLR")
    ax.plot(xs_plr_f, fiveg_plr_clean, color=G5,   linewidth=1.5, label="5G PLR")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set_ylabel("PLR (%)")
    ax.set_title("Actual Packet Loss Rate per Iteration")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.0f%%" % v))

    # --- Panel 3: Weighted (experienced) quality ---
    ax = axs[2]
    wrt_clean = [v for v in weighted_rtt if v is not None]
    wpl_clean = [v for v in weighted_plr if v is not None]
    xs_wrt = [x for x, v in zip(xs, weighted_rtt) if v is not None]
    xs_wpl = [x for x, v in zip(xs, weighted_plr) if v is not None]
    ax.plot(xs_wrt, wrt_clean, color=WGT, linewidth=1.5, label="Weighted RTT (ms)")
    ax.set_ylabel("Weighted RTT (ms)", color=WGT)
    ax.tick_params(axis="y", labelcolor=WGT)
    if wpl_clean:
        ax2 = ax.twinx()
        ax2.plot(xs_wpl, wpl_clean, color="#FF9800", linewidth=1.5,
                 linestyle="--", label="Weighted PLR (%)")
        ax2.set_ylabel("Weighted PLR (%)", color="#FF9800")
        ax2.tick_params(axis="y", labelcolor="#FF9800")
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.0f%%" % v))
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax.set_title("Experienced Quality (weighted by agent action)")
    ax.grid(alpha=0.3)

    # --- Panel 4: Agent action ---
    ax = axs[3]
    ratio_clean = [v for v in wifi_ratio if v is not None]
    std_clean   = [v for v in wifi_ratio_std if v is not None]
    xs_ratio    = [x for x, v in zip(xs, wifi_ratio) if v is not None]
    ax.plot(xs_ratio, ratio_clean, color=ACT, linewidth=1.5, label="WiFi ratio (mean)")
    if len(std_clean) == len(ratio_clean):
        lo = [max(0.0, r - s) for r, s in zip(ratio_clean, std_clean)]
        hi = [min(1.0, r + s) for r, s in zip(ratio_clean, std_clean)]
        ax.fill_between(xs_ratio, lo, hi, alpha=0.15, color=ACT, label="± std")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, label="50/50 split")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("WiFi ratio")
    ax.set_xlabel("Iteration")
    ax.set_title("Agent Action (WiFi steering ratio)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("Network Quality & Agent Behaviour Dashboard", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_actual_rtt_plr(rows: List[Dict[str, Any]], out_path: Path) -> None:
    filtered = [r for r in rows if r.get("wifi_rtt_ms_mean") is not None]
    if not filtered:
        return

    xs = [r["iteration"] for r in filtered]
    wifi_rtt_mean  = [r.get("wifi_rtt_ms_mean") for r in filtered]
    wifi_rtt_min   = [r.get("wifi_rtt_ms_min")  for r in filtered]
    wifi_rtt_max   = [r.get("wifi_rtt_ms_max")  for r in filtered]
    fiveg_rtt_mean = [r.get("fiveg_rtt_ms_mean") for r in filtered]
    fiveg_rtt_min  = [r.get("fiveg_rtt_ms_min")  for r in filtered]
    fiveg_rtt_max  = [r.get("fiveg_rtt_ms_max")  for r in filtered]
    wifi_plr  = [v * 100 if v is not None else None for v in [r.get("wifi_plr_mean")  for r in filtered]]
    fiveg_plr = [v * 100 if v is not None else None for v in [r.get("fiveg_plr_mean") for r in filtered]]

    WIFI = "#2196F3"
    G5   = "#FF5722"

    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # --- Panel 1: RTT ---
    ax = axs[0]
    ax.plot(xs, wifi_rtt_mean, color=WIFI, linewidth=1.8, label="WiFi RTT (mean)", zorder=3)
    if all(v is not None for v in (wifi_rtt_min + wifi_rtt_max)):
        ax.fill_between(xs, wifi_rtt_min, wifi_rtt_max, alpha=0.18, color=WIFI, label="WiFi min–max")
    ax.plot(xs, fiveg_rtt_mean, color=G5, linewidth=1.8, label="5G RTT (mean)", zorder=3)
    if all(v is not None for v in (fiveg_rtt_min + fiveg_rtt_max)):
        ax.fill_between(xs, fiveg_rtt_min, fiveg_rtt_max, alpha=0.18, color=G5, label="5G min–max")
    ax.set_ylabel("RTT (ms)")
    ax.set_title("Actual Path RTT per Iteration (WiFi vs 5G)")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3)

    # --- Panel 2: PLR ---
    ax = axs[1]
    xs_pw = [x for x, v in zip(xs, wifi_plr)  if v is not None]
    xs_pf = [x for x, v in zip(xs, fiveg_plr) if v is not None]
    ys_pw = [v for v in wifi_plr  if v is not None]
    ys_pf = [v for v in fiveg_plr if v is not None]
    ax.plot(xs_pw, ys_pw, color=WIFI, linewidth=1.8, label="WiFi PLR")
    ax.plot(xs_pf, ys_pf, color=G5,   linewidth=1.8, label="5G PLR")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Packet Loss Rate (%)")
    ax.set_xlabel("Iteration")
    ax.set_title("Actual Packet Loss Rate per Iteration (WiFi vs 5G)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%.0f%%" % v))

    fig.suptitle("Raw Network Conditions  (no weighting by agent action)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cost_breakdown_single(
    xs, rtt_cost, plr_cost, stab_cost, ax, use_smooth: bool, subtitle: str
) -> None:
    import statistics

    def smooth(ys, w=5):
        out = []
        for i in range(len(ys)):
            window = ys[max(0, i - w // 2): i + w // 2 + 1]
            out.append(statistics.mean(window))
        return out

    RTT_COLOR  = "#1565C0"
    PLR_COLOR  = "#FB8C00"
    STAB_COLOR = "#C62828"

    rtt_  = smooth(rtt_cost)  if use_smooth else rtt_cost
    plr_  = smooth(plr_cost)  if use_smooth else plr_cost
    stab_ = smooth(stab_cost) if use_smooth else stab_cost

    bottom_rtt   = rtt_
    bottom_plr   = [r + p for r, p in zip(rtt_, plr_)]
    bottom_total = [r + p + s for r, p, s in zip(rtt_, plr_, stab_)]

    ax.fill_between(xs, 0,           bottom_rtt,   alpha=0.75, color=RTT_COLOR,  label="RTT penalty")
    ax.fill_between(xs, bottom_rtt,  bottom_plr,   alpha=0.75, color=PLR_COLOR,  label="PLR penalty")
    ax.fill_between(xs, bottom_plr,  bottom_total, alpha=0.75, color=STAB_COLOR, label="Stability penalty")
    ax.plot(xs, bottom_total, color="black", linewidth=1.2, linestyle="--", label="Total cost")
    ax.annotate("start: %.0f" % bottom_total[0],
                xy=(xs[0], bottom_total[0]), xytext=(xs[0] + 2, bottom_total[0] * 1.03),
                fontsize=8, color="black")
    ax.annotate("end: %.0f" % bottom_total[-1],
                xy=(xs[-1], bottom_total[-1]), xytext=(xs[-1] - 12, bottom_total[-1] * 1.03),
                fontsize=8, color="black")
    ax.axhline(0, color="green", linewidth=1.0, linestyle=":", label="Optimal (0)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost per episode (penalty × steps)")
    ax.set_title(subtitle)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.25)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(bottom=0)


def plot_cost_breakdown_stacked(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Stacked area chart: total cost = |RTT penalty| + |PLR penalty| + |Stability penalty|.

    Shows how each penalty component contributes to the total negative reward and
    how the total cost shrinks as the agent learns — matching the hand-drawn sketch.

    Saves two files: out_path (smoothed) and out_path.stem + '_raw' (unsmoothed).
    """
    filtered = [
        r for r in rows
        if r.get("rtt_term_mean") is not None
        and r.get("plr_term_mean") is not None
        and r.get("stability_term_mean") is not None
    ]
    if not filtered:
        return

    xs = [r["iteration"] for r in filtered]
    steps = [r.get("episode_len_mean") or 200.0 for r in filtered]
    rtt_cost  = [abs(r["rtt_term_mean"])       * s for r, s in zip(filtered, steps)]
    plr_cost  = [abs(r["plr_term_mean"])       * s for r, s in zip(filtered, steps)]
    stab_cost = [abs(r["stability_term_mean"]) * s for r, s in zip(filtered, steps)]

    suptitle = "Total Cost Breakdown: How Each Penalty Shrinks Over Training"

    for use_smooth, suffix, subtitle in [
        (True,  "",     "Smoothed (window=5)"),
        (False, "_raw", "Raw (unsmoothed)"),
    ]:
        save_path = out_path.parent / (out_path.stem + suffix + out_path.suffix)
        fig, ax = plt.subplots(figsize=(13, 5))
        _plot_cost_breakdown_single(xs, rtt_cost, plr_cost, stab_cost, ax, use_smooth, subtitle)
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)


def plot_convergence_dashboard(rows: List[Dict[str, Any]], out_path: Path) -> None:
    xs = [r["iteration"] for r in rows]

    def _y(key):
        return [r.get(key) for r in rows]

    reward   = _y("episode_reward_mean")
    entropy  = _y("learner_entropy")
    vf_loss  = _y("learner_vf_loss")
    ratio    = _y("wifi_ratio_mean")

    fig, axs = plt.subplots(2, 2, figsize=(13, 8))

    def _plot(ax, ys, label, color, ylabel):
        xs_ = [x for x, y in zip(xs, ys) if y is not None]
        ys_ = [y for y in ys if y is not None]
        if xs_:
            ax.plot(xs_, ys_, color=color, linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    _plot(axs[0][0], reward,  "Episode Reward (mean)",   "#2196F3", "Reward")
    _plot(axs[0][1], entropy, "Policy Entropy",           "#FF9800", "Entropy")
    _plot(axs[1][0], vf_loss, "Value Function Loss",      "#F44336", "VF Loss")
    _plot(axs[1][1], ratio,   "WiFi Ratio (mean action)", "#4CAF50", "WiFi Ratio")

    ax_ent = axs[0][1]
    ent_vals = [y for y in entropy if y is not None]
    if ent_vals:
        ax_ent.axhline(ent_vals[0], color="grey", linestyle="--", linewidth=0.8,
                       label="initial entropy")
        ax_ent.legend(fontsize=8)

    fig.suptitle("Convergence Dashboard", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reward_breakdown_stacked(rows: List[Dict[str, Any]], out_path: Path) -> None:

    xs      = [r["iteration"] for r in rows]
    rtt     = np.array([r.get("rtt_term_mean", 0.0) or 0.0 for r in rows])
    plr     = np.array([r.get("plr_term_mean", 0.0) or 0.0 for r in rows])
    stab    = np.array([r.get("stability_term_mean", 0.0) or 0.0 for r in rows])
    stab_neg = np.abs(stab)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(xs, np.abs(rtt), np.abs(plr), stab_neg,
                 labels=["RTT penalty", "PLR penalty", "Stability penalty"],
                 colors=["#42A5F5", "#EF5350", "#FFA726"],
                 alpha=0.75)
    total = [r.get("episode_reward_mean") for r in rows]
    total_xs = [x for x, y in zip(xs, total) if y is not None]
    total_ys = [y for y in total if y is not None]
    if total_xs:
        ax2 = ax.twinx()
        ax2.plot(total_xs, total_ys, color="black", linewidth=1.5,
                 linestyle="--", label="Total reward")
        ax2.set_ylabel("Total reward (mean)")
        ax2.legend(loc="upper right", fontsize=8)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Component magnitude (abs)")
    ax.set_title("Reward Component Breakdown Over Training")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_path_quality_scatter_rtt(records: List[Dict[str, Any]], out_path: Path) -> None:
    wifi_rtt = [r.get("wifi_rtt_ms") for r in records]
    fiveg_rtt = [r.get("fiveg_rtt_ms") for r in records]
    ratio = [r.get("wifi_ratio") for r in records]

    pts = [(w, f, a) for w, f, a in zip(wifi_rtt, fiveg_rtt, ratio)
           if w is not None and f is not None and a is not None]
    if not pts:
        return

    ws, fs, rs = zip(*pts)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(ws, fs, c=rs, cmap="RdYlGn", alpha=0.4, s=8,
                    vmin=0.0, vmax=1.0, edgecolor='none')
    cbar = plt.colorbar(sc, ax=ax, label="WiFi ratio (0=5G only, 1=WiFi only)")
    cbar.solids.set(alpha=1)

    lim = max(max(ws, default=1), max(fs, default=1)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, alpha=0.5, label="Equal RTT")
    ax.set_xlabel("WiFi RTT (ms)")
    ax.set_ylabel("5G RTT (ms)")
    ax.set_title("Path Quality vs Agent Decision\n(green = WiFi preferred, red = 5G preferred)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_path_quality_scatter_plr(records: List[Dict[str, Any]], out_path: Path) -> None:
    wifi_plr = [r.get("wifi_plr") for r in records]
    fiveg_plr = [r.get("fiveg_plr") for r in records]
    ratio = [r.get("wifi_ratio") for r in records]

    pts = [(w, f, a) for w, f, a in zip(wifi_plr, fiveg_plr, ratio)
           if w is not None and f is not None and a is not None]
    if not pts:
        return

    ws, fs, rs = zip(*pts)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(ws, fs, c=rs, cmap="RdYlGn", alpha=0.4, s=8,
                    vmin=0.0, vmax=1.0, edgecolor='none')
    cbar = plt.colorbar(sc, ax=ax, label="WiFi ratio (0=5G only, 1=WiFi only)")
    cbar.solids.set(alpha=1)

    lim = max(max(ws, default=1), max(fs, default=1)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, alpha=0.5, label="Equal PLR")
    ax.set_xlabel("WiFi PLR")
    ax.set_ylabel("5G PLR")
    ax.set_title("Path Quality vs Agent Decision\n(green = WiFi preferred, red = 5G preferred)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def get_reward(wifi_rtt_ms, fiveg_rtt_ms, wifi_plr, fiveg_plr, wifi_ratio, alpha=0):
    reward, _ = RLEnv.get_reward_and_metrics([wifi_rtt_ms * 1e-3, fiveg_rtt_ms * 1e-3, wifi_plr, fiveg_plr], wifi_ratio, None, config.PMF_PROBE_TIMEOUT_MS / 1_000.0, alpha=alpha)
    return reward


def compute_reward_gap(df):
    df["reward_gap"] = np.asarray([
        get_reward(wifi_rtt_ms, fiveg_rtt_ms, wifi_plr, fiveg_plr, 1.0) - get_reward(wifi_rtt_ms, fiveg_rtt_ms, wifi_plr, fiveg_plr, 0.0)
        for wifi_rtt_ms, fiveg_rtt_ms, wifi_plr, fiveg_plr in zip(df["wifi_rtt_ms"], df["fiveg_rtt_ms"], df["wifi_plr"], df["fiveg_plr"])
    ])


def plot_path_quality_ratio_heatmap(records: List[Dict[str, Any]], out_path: Path) -> None:
    df = pd.DataFrame(records)

    metrics = [
        "wifi_rtt_ms", "fiveg_rtt_ms", "wifi_plr", "fiveg_plr",
        "wifi_ratio", "reward_gap",
    ]
    episodes = df.groupby("episode_idx")[metrics].mean()

    rtt_gap_ms = episodes["wifi_rtt_ms"] - episodes["fiveg_rtt_ms"]
    plr_gap_pp = 100 * (episodes["wifi_plr"] - episodes["fiveg_plr"])

    rtt_bins = pd.cut(rtt_gap_ms, [-np.inf, -15, -5, 5, 15, np.inf])
    plr_bins = pd.cut(plr_gap_pp, [-np.inf, -5, -3, -1, 1, 3, 5, np.inf])

    cells = episodes.groupby([rtt_bins, plr_bins], observed=False)["wifi_ratio"]
    means = cells.mean().unstack()
    counts = cells.count().unstack()

    fig, (ax, reward_ax) = plt.subplots(1, 2, figsize=(16, 5), layout="constrained")
    heatmap = ax.imshow(
        means.to_numpy(), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"
    )
    fig.colorbar(heatmap, ax=ax, label="Mean Wi-Fi ratio")

    for row in range(len(means.index)):
        for col in range(len(means.columns)):
            count = counts.iat[row, col]
            if count:
                ax.text(
                    col, row, f"{means.iat[row, col]:.2f}\nn={count}",
                    ha="center", va="center", fontsize=8,
                )

    ax.set_xticks(range(len(means.columns)), means.columns.astype(str))
    ax.set_yticks(range(len(means.index)), means.index.astype(str))
    ax.set_xlabel("Wi-Fi PLR - 5G PLR (percentage points)")
    ax.set_ylabel("Wi-Fi RTT - 5G RTT (ms)")

    reward_means = (
        episodes.groupby([rtt_bins, plr_bins], observed=False)["reward_gap"]
        .mean()
        .unstack()
        .reindex_like(means)
    )
    limit = np.nanmax(np.abs(reward_means.to_numpy())) or 1.0

    reward_heatmap = reward_ax.imshow(
        reward_means.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto"
    )
    fig.colorbar(reward_heatmap, ax=reward_ax, label="Reward gap (Wi-Fi − 5G)")
    reward_ax.set_xticks(range(len(means.columns)), means.columns.astype(str))
    reward_ax.set_yticks(range(len(means.index)), means.index.astype(str))
    reward_ax.set_xlabel("Wi-Fi PLR − 5G PLR (percentage points)")
    reward_ax.set_ylabel("Wi-Fi RTT − 5G RTT (ms)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_path_quality_plr_episode_average(
    records: List[Dict[str, Any]],
    out_path: Path,
    *,
    show_reward_gap: bool = False,
) -> None:
    if not records:
        raise ValueError("No training records to plot.")

    df = pd.DataFrame(records)
    metrics = ["wifi_rtt_ms", "fiveg_rtt_ms", "wifi_plr", "fiveg_plr", "wifi_ratio"]

    if show_reward_gap:
        compute_reward_gap(df)
        metrics.append("reward_gap")

    # Assumes episode_idx increases in training order
    by_episode = df.groupby("episode_idx", sort=True)
    episodes = by_episode[metrics].mean()
    episode_sizes = by_episode.size()
    episode_midpoints = episode_sizes.cumsum() - episode_sizes / 2

    phases = ["[0%, 25%]", "(25%, 50%]", "(50%, 75%]", "(75%, 100%]"]
    episodes["phase"] = pd.cut(
        episode_midpoints / episode_sizes.sum(),
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=phases,
        include_lowest=True,
    )

    rtt_gap_ms = episodes["wifi_rtt_ms"] - episodes["fiveg_rtt_ms"]
    plr_gap_pp = 100 * (episodes["wifi_plr"] - episodes["fiveg_plr"])

    rtt_labels = ["≤-15", "-15 to -5", "-5 to +5", "+5 to +15", ">+15"]
    plr_labels = [
        "≤-5", "-5 to -3", "-3 to -1", "-1 to +1",
        "+1 to +3", "+3 to +5", ">+5",
    ]

    episodes["rtt_bin"] = pd.cut(
        rtt_gap_ms,
        bins=[-np.inf, -15, -5, 5, 15, np.inf],
        labels=rtt_labels,
    )
    episodes["plr_bin"] = pd.cut(
        plr_gap_pp,
        bins=[-np.inf, -5, -3, -1, 1, 3, 5, np.inf],
        labels=plr_labels,
    )

    grouped = episodes.groupby(["phase", "rtt_bin", "plr_bin"], observed=False)
    ratio_cells = grouped["wifi_ratio"].agg(["mean", "count"])

    if show_reward_gap:
        reward_cells = grouped["reward_gap"].mean()
        reward_limit = reward_cells.abs().max()
        if not np.isfinite(reward_limit) or reward_limit == 0:
            reward_limit = 1.0

    n_rows = 2 if show_reward_gap else 1
    fig, axes = plt.subplots(
        n_rows,
        len(phases),
        figsize=(18, 4.5 * n_rows),
        sharex="col",
        sharey=True,
        squeeze=False,
        layout="constrained",
    )

    for col, phase in enumerate(phases):
        ratio_ax = axes[0, col]
        phase_cells = ratio_cells.xs(phase, level="phase")
        means = phase_cells["mean"].unstack("plr_bin")
        counts = phase_cells["count"].unstack("plr_bin")

        ratio_heatmap = ratio_ax.imshow(
            means.to_numpy(), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"
        )

        for row_idx, bin_idx in zip(*np.nonzero(counts.to_numpy())):
            mean = means.iat[row_idx, bin_idx]
            count = counts.iat[row_idx, bin_idx]
            ratio_ax.text(
                bin_idx,
                row_idx,
                f"{mean:.2f}\nn={count}",
                ha="center",
                va="center",
                fontsize=8,
            )

        ratio_ax.set_title(phase)

        if show_reward_gap:
            reward_means = reward_cells.xs(phase, level="phase").unstack("plr_bin")
            reward_heatmap = axes[1, col].imshow(
                reward_means.to_numpy(),
                cmap="RdBu",
                vmin=-reward_limit,
                vmax=reward_limit,
                aspect="auto",
            )

        axes[-1, col].set_xticks(
            range(len(plr_labels)), plr_labels, rotation=45, ha="right"
        )

    axes[0, 0].set_yticks(range(len(rtt_labels)), rtt_labels)
    fig.supxlabel("Wi-Fi PLR - 5G PLR (percentage points)")
    fig.supylabel("Wi-Fi RTT - 5G RTT (ms)")
    fig.colorbar(ratio_heatmap, ax=axes[0], label="Mean Wi-Fi ratio")

    if show_reward_gap:
        fig.colorbar(
            reward_heatmap, ax=axes[1], label="Reward gap (Wi-Fi - 5G)"
        )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_path_quality_scatter_rtt_vs_plr(records: List[Dict[str, Any]], out_path: Path) -> None:
    wifi_rtt = [r.get("wifi_rtt_ms") for r in records]
    wifi_plr = [r.get("wifi_plr") for r in records]
    ratio = [r.get("wifi_ratio") for r in records]

    pts = [(w, f, a) for w, f, a in zip(wifi_rtt, wifi_plr, ratio)
           if w is not None and f is not None and a is not None]

    if not pts:
        return

    ws, fs, rs = zip(*pts)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(ws, fs, c=rs, cmap="RdYlGn", alpha=0.4, s=8,
                    vmin=0.0, vmax=1.0, edgecolor='none')
    cbar = plt.colorbar(sc, ax=ax, label="WiFi ratio (0=5G only, 1=WiFi only)")
    cbar.solids.set(alpha=1)

    ax.set_xlabel("WiFi RTT (ms)")
    ax.set_ylabel("WiFi PLR")
    ax.set_title("Path Quality vs Agent Decision\n(green = WiFi preferred, red = 5G preferred)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learner_diagnostics(rows: List[Dict[str, Any]], out_path: Path) -> None:
    xs = [r["iteration"] for r in rows]
    kl = [r.get("learner_kl") for r in rows]
    ent = [r.get("learner_entropy") for r in rows]
    pol = [r.get("learner_policy_loss") for r in rows]
    vf = [r.get("learner_vf_loss") for r in rows]

    if not any(v is not None for v in kl + ent + pol + vf):
        return

    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    series = [
        ("Learner KL", kl, axs[0][0]),
        ("Entropy", ent, axs[0][1]),
        ("Policy Loss", pol, axs[1][0]),
        ("Value Loss", vf, axs[1][1]),
    ]
    for title, ys, ax in series:
        plot_x = [x for x, y in zip(xs, ys) if y is not None]
        plot_y = [y for y in ys if y is not None]
        if plot_x:
            ax.plot(plot_x, plot_y, linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.grid(alpha=0.3)

    fig.suptitle("Training Diagnostics")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all(run_dir):
    results = load_results(run_dir)

    rows = results.training_metrics
    plot_reward(rows, run_dir / "reward_curve.png")
    plot_iter_time(rows, run_dir / "iteration_time.png")
    plot_learner_diagnostics(rows, run_dir / "training_diagnostics.png")
    plot_rtt_conditions(rows, run_dir / "rtt_conditions.png")
    plot_plr_conditions(rows, run_dir / "plr_conditions.png")
    plot_action_stats(rows, run_dir / "action_stats.png")
    plot_reward_components(rows, run_dir / "reward_components.png")
    plot_observation_age(rows, run_dir / "observation_age.png")
    plot_convergence_dashboard(rows, run_dir / "convergence_dashboard.png")
    plot_reward_breakdown_stacked(rows, run_dir / "reward_breakdown_stacked.png")
    plot_actual_rtt_plr(rows, run_dir / "actual_rtt_plr.png")
    plot_cost_breakdown_stacked(rows, run_dir / "cost_breakdown_stacked.png")

    episode_rows = results.episode_metrics
    plot_total_reward_per_episode(episode_rows, run_dir / "total_reward_per_episode.png")

    step_records = results.step_metrics
    plot_latency(
        step_records,
        run_dir / "latency_over_time.png",
        title="Training Step Latency Over Time",
    )
    if any(r.get("inter_step_time_ms") is not None for r in step_records):
        plot_decision_time_over_time(
            step_records,
            run_dir / "inter_step_time.png",
            "inter_step_time_ms",
            "Inter-Step Time (ms)",
            title="Training Inter-Step Time",
        )
        plot_decision_time_histogram(
            step_records,
            run_dir / "inter_step_time_histogram.png",
            "inter_step_time_ms",
            "Inter-Step Time (ms)",
            title="Training Inter-Step Time Distribution",
        )
    plot_ratio(step_records, run_dir / "ratio_over_time.png")
    plot_network_distribution(step_records, run_dir / "network_distribution.png")
    plot_action_trajectory(step_records, run_dir / "action_trajectory.png")
    plot_path_quality_scatter_rtt(step_records, run_dir / "path_quality_scatter_rtt.png")
    plot_path_quality_scatter_plr(step_records, run_dir / "path_quality_scatter_plr.png")
    plot_path_quality_scatter_rtt_vs_plr(step_records, run_dir / "path_quality_scatter_rtt_vs_plr.png")
    # plot_path_quality_ratio_heatmap(results.step_metrics, run_dir / "path_quality_ratio_heatmap.png")
    # plot_path_quality_ratio_heatmap(results.step_metrics[-int(len(results.step_metrics) / 10):], run_dir / "path_quality_ratio_heatmap_end.png")
    plot_path_quality_plr_episode_average(results.step_metrics, run_dir / "path_quality_ratio_heatmap.png")
    plot_path_quality_plr_episode_average(results.step_metrics, run_dir / "path_quality_ratio_heatmap_reward_gap.png", show_reward_gap=True)
    plot_network_quality_dashboard(
        rows, run_dir / "network_quality_dashboard.png",
        step_records=step_records,
    )
    plot_bytes_sent(step_records, run_dir / "bytes_sent.png")

    if results.has_scenarios:
        plot_reward_by_traffic_class(episode_rows, run_dir / "reward_by_traffic_class.png")
        plot_scenario_distribution(episode_rows, run_dir / "scenario_distribution.png")
        plot_action_by_scenario(episode_rows, run_dir / "action_by_scenario.png")
        plot_reward_heatmap(episode_rows, run_dir / "reward_heatmap.png")
        plot_rtt_by_traffic_class(step_records, run_dir / "rtt_by_traffic_class.png")
        plot_plr_by_traffic_class(step_records, run_dir / "plr_by_traffic_class.png")
