# shared utilities for train.py and plot_training.py.

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import yaml


def utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def create_run_dir(base: Path, algo: str, tag: str) -> Path:
    run_dir = base / "results" / "training" / algo / f"{utc_ts()}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    return run_dir


def resolve_run_dir(base: Path, algo: str, tag: str, run_dir_arg: str | None) -> Path:
    if run_dir_arg:
        run_dir = Path(run_dir_arg).expanduser()
        if not run_dir.is_absolute():
            run_dir = (base / run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        return run_dir
    return create_run_dir(base, algo, tag)


def load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def default_config_path(repo_root: Path, algo: str) -> Path:
    return repo_root / "configs" / "training" / f"{algo}.yaml"


def normalize_checkpoint_path(checkpoint_obj: Any) -> str:
    if isinstance(checkpoint_obj, str):
        return checkpoint_obj
    checkpoint = getattr(checkpoint_obj, "checkpoint", None)
    if checkpoint is not None:
        path = getattr(checkpoint, "path", None)
        if path:
            return str(path)
    return str(checkpoint_obj)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


STEP_CSV_COLUMNS = [
    "episode_idx",
    "step",
    "experiment_elapsed_s",
    "episode_elapsed_s",
    "step_time_ms", "inter_step_time_ms",
    "wifi_rtt_ms", "fiveg_rtt_ms", "wifi_plr", "fiveg_plr",
    "wifi_rtt_min_ms", "wifi_rtt_max_ms", "wifi_rtt_std_ms",
    "fiveg_rtt_min_ms", "fiveg_rtt_max_ms", "fiveg_rtt_std_ms",
    "observation_age_ms",
    "wifi_ratio", "fiveg_ratio",
    "weighted_rtt_ms", "weighted_plr", "delta_action",
    "rtt_term", "plr_term", "stability_term", "reward_total",
    "scenario_label",
    "traffic_class",
    "rtt_preset_idx",
    "loss_pair_idx",
    "capacity_ratio_idx",
    "cross_traffic_level_idx",
    "wifi_extra_delay_ms",
    "fiveg_extra_delay_ms",
    "wifi_loss_pct",
    "fiveg_loss_pct",
    "wifi_rate_limit_mbps",
    "fiveg_rate_limit_mbps",
    "wifi_valid",
    "fiveg_valid",
    "user_data_mode",
    "user_data_mbps",
    "bursty_mbit_per_period",
    "bursty_period_s",
    "delta_bytes_sent_fifo",
    "delta_bytes_sent_wifi",
    "delta_bytes_sent_fiveg",
    "delta_time_monotonic",
    "pacer_sleep_time_ms",
    "pacer_outside_time_ms",
    "pacer_obs_time_ms",
    "timestamp_ratio_sent",
    "timestamp_ratio_applied",
    "timestamp_observation",
]


def save_step_csv(records: List[Dict[str, Any]], path: Path) -> None:
    """Write per-step training records to CSV."""
    if not records:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STEP_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def _safe_mean(values: List) -> float | None:
    nums = [v for v in values if v is not None]
    return round(sum(nums) / len(nums), 6) if nums else None


def _safe_min(values: List) -> float | None:
    nums = [v for v in values if v is not None]
    return round(min(nums), 6) if nums else None


def _safe_max(values: List) -> float | None:
    nums = [v for v in values if v is not None]
    return round(max(nums), 6) if nums else None


def _safe_std(values: List) -> float | None:
    nums = [v for v in values if v is not None]
    if len(nums) < 2:
        return None
    mean = sum(nums) / len(nums)
    var = sum((x - mean) ** 2 for x in nums) / len(nums)
    return round(var ** 0.5, 6)


def _aggregate_iter_records(iter_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-iteration aggregates from step records."""
    if not iter_records:
        return {}
    return {
        "wifi_rtt_ms_mean": _safe_mean([r.get("wifi_rtt_ms") for r in iter_records]),
        "wifi_rtt_ms_min": _safe_min([r.get("wifi_rtt_ms") for r in iter_records]),
        "wifi_rtt_ms_max": _safe_max([r.get("wifi_rtt_ms") for r in iter_records]),
        "fiveg_rtt_ms_mean": _safe_mean([r.get("fiveg_rtt_ms") for r in iter_records]),
        "fiveg_rtt_ms_min": _safe_min([r.get("fiveg_rtt_ms") for r in iter_records]),
        "fiveg_rtt_ms_max": _safe_max([r.get("fiveg_rtt_ms") for r in iter_records]),
        "wifi_rtt_std_ms_mean": _safe_mean([r.get("wifi_rtt_std_ms") for r in iter_records]),
        "fiveg_rtt_std_ms_mean": _safe_mean([r.get("fiveg_rtt_std_ms") for r in iter_records]),
        "wifi_plr_mean": _safe_mean([r.get("wifi_plr") for r in iter_records]),
        "fiveg_plr_mean": _safe_mean([r.get("fiveg_plr") for r in iter_records]),
        "wifi_ratio_mean": _safe_mean([r.get("wifi_ratio") for r in iter_records]),
        "wifi_ratio_std": _safe_std([r.get("wifi_ratio") for r in iter_records]),
        "weighted_rtt_ms_mean": _safe_mean([r.get("weighted_rtt_ms") for r in iter_records]),
        "weighted_plr_mean": _safe_mean([r.get("weighted_plr") for r in iter_records]),
        "rtt_term_mean": _safe_mean([r.get("rtt_term") for r in iter_records]),
        "plr_term_mean": _safe_mean([r.get("plr_term") for r in iter_records]),
        "stability_term_mean": _safe_mean([r.get("stability_term") for r in iter_records]),
        "observation_age_ms_mean": _safe_mean([r.get("observation_age_ms") for r in iter_records]),
        "observation_age_ms_max": _safe_max([r.get("observation_age_ms") for r in iter_records]),
    }


def extract_metrics(
    result: Dict[str, Any],
    iteration_idx: int,
    iter_s: float,
    elapsed_s: float,
    iter_records: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    env_runners = result.get("env_runners", {}) if isinstance(result, dict) else {}
    reward_mean = result.get("episode_reward_mean")
    reward_min = result.get("episode_reward_min")
    reward_max = result.get("episode_reward_max")
    episode_len_mean = result.get("episode_len_mean")
    if episode_len_mean is None:
        episode_len_mean = env_runners.get("episode_len_mean")

    episodes_this_iter = env_runners.get("episodes_this_iter")

    custom_metrics = result.get("custom_metrics", {}) if isinstance(result, dict) else {}
    if not custom_metrics and isinstance(env_runners, dict):
        custom_metrics = env_runners.get("custom_metrics", {}) or {}

    if reward_mean is None:
        reward_mean = env_runners.get("episode_reward_mean")
    if reward_min is None:
        reward_min = env_runners.get("episode_reward_min")
    if reward_max is None:
        reward_max = env_runners.get("episode_reward_max")

    row = {
        "iteration": iteration_idx,
        "iteration_time_s": round(iter_s, 4),
        "elapsed_time_s": round(elapsed_s, 4),
        "episode_reward_mean": reward_mean,
        "episode_reward_min": reward_min,
        "episode_reward_max": reward_max,
        "episode_len_mean": episode_len_mean,
        "episodes_this_iter": episodes_this_iter,
        "timesteps_total": result.get("timesteps_total"),
        "num_env_steps_sampled": result.get("num_env_steps_sampled"),
        "num_env_steps_trained": result.get("num_env_steps_trained"),
        "learner_kl": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("learner_stats", {}).get("kl"),
        "learner_entropy": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("learner_stats", {}).get("entropy"),
        "learner_policy_loss": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("learner_stats", {}).get("policy_loss"),
        "learner_vf_loss": result.get("info", {}).get("learner", {}).get("default_policy", {}).get("learner_stats", {}).get("vf_loss"),
    }

    if iter_records:
        row.update(_aggregate_iter_records(iter_records))

    return row


def extract_episode_rows(
    result: Dict[str, Any],
    iteration_idx: int,
    start_episode_idx: int,
) -> Tuple[List[Dict[str, Any]], int]:
    env_runners = result.get("env_runners", {}) if isinstance(result, dict) else {}
    hist_stats = env_runners.get("hist_stats", {}) if isinstance(env_runners, dict) else {}
    rewards = hist_stats.get("episode_reward", []) if isinstance(hist_stats, dict) else []
    lengths = hist_stats.get("episode_lengths", []) if isinstance(hist_stats, dict) else []

    n = env_runners.get("episodes_this_iter")
    if n is not None:
        rewards, lengths = rewards[-n:], lengths[-n:]

    rows: List[Dict[str, Any]] = []
    ep_idx = start_episode_idx
    for i in range(n):
        ep_idx += 1
        reward = rewards[i]
        length = lengths[i]
        rows.append(
            {
                "episode_index": ep_idx,
                "iteration": iteration_idx,
                "episode_reward_total": reward,
                "episode_steps": length,
            }
        )
    return rows, ep_idx


def enrich_episode_rows_with_scenarios(
    episode_rows: List[Dict[str, Any]],
    step_records: List[Dict[str, Any]],
) -> None:
    #add scenario metadata to episode rows by looking up step records.

    #each episode row gets scenario_label, traffic_class, and per-episode
    #aggregates (mean wifi_ratio, mean reward) derived from step-level data.
    #modifies episode_rows in place.
    if not step_records:
        return

    episodes: Dict[int, List[Dict[str, Any]]] = {}
    for r in step_records:
        eidx = r.get("episode_idx")
        if eidx is not None:
            episodes.setdefault(eidx, []).append(r)

    for ep_row in episode_rows:
        ep_idx = ep_row.get("episode_index")
        steps = episodes.get(ep_idx, [])
        if not steps:
            continue

        ep_row["scenario_label"] = steps[0].get("scenario_label")
        ep_row["traffic_class"] = steps[0].get("traffic_class")
        ep_row["capacity_ratio_idx"] = steps[0].get("capacity_ratio_idx")
        wifi_ratios = [s["wifi_ratio"] for s in steps if s.get("wifi_ratio") is not None]
        rewards = [s["reward_total"] for s in steps if s.get("reward_total") is not None]
        ep_row["wifi_ratio_mean"] = round(sum(wifi_ratios) / len(wifi_ratios), 6) if wifi_ratios else None
        ep_row["reward_mean_per_step"] = round(sum(rewards) / len(rewards), 6) if rewards else None


def save_metrics_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_episode_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise ValueError(f"File {path} not found!")
    with path.open("r") as f:
        reader = csv.DictReader(f)
        return list(reader)


@dataclass
class TrainingResults:
    training_metrics: List[Dict[str, Any]]
    episode_metrics: List[Dict[str, Any]]
    step_metrics: List[Dict[str, Any]]
    has_scenarios: bool


def load_results(run_dir) -> TrainingResults:
    training_metrics = load_csv(run_dir / "training_metrics.csv")
    episode_metrics = load_csv(run_dir / "episode_metrics.csv")
    step_metrics = load_csv(run_dir / "training_step_records.csv")

    for r in training_metrics:
        for k, v in r.items():
            if v != "" and k != "iteration":
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass
            elif k == "iteration":
                r[k] = int(float(v))

    # coerce string fields from CSV back to numeric types
    _str_fields = {"scenario_label", "traffic_class", "user_data_mode"}
    for r in episode_metrics:
        for k, v in r.items():
            if v == "" or k in _str_fields:
                continue
            if k in ("episode_index", "iteration"):
                try:
                    r[k] = int(float(v))
                except (ValueError, TypeError):
                    pass
            else:
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass

    for r in step_metrics:
        for k, v in r.items():
            if v == "" or k in _str_fields:
                continue
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass

    if not episode_metrics[0].get("scenario_label"):
        enrich_episode_rows_with_scenarios(episode_metrics, step_metrics)

    # detect whether this run used scenarios
    has_scenarios = any(r.get("scenario_label") for r in episode_metrics)

    return TrainingResults(
        training_metrics=training_metrics,
        episode_metrics=episode_metrics,
        step_metrics=step_metrics,
        has_scenarios=has_scenarios
    )
