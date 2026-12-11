# random scenario sampling for RL training (per-class 3x3 grid).
from __future__ import annotations

import logging
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional

from scenarios.config_space import (
    CapacityRatio,
    CrossTrafficIfaceMode,
    ScenarioSettings,
    TrafficConfig,
    WiFiFiveGPair,
    cross_traffic_bottleneck_mbps,
    wifi_fiveg_mbps_for_ratio,
)

logger = logging.getLogger(__name__)


@dataclass
class ScenarioConfig:
    traffic_idx: int = 0
    rtt_preset_idx: int = 0
    loss_pair_idx: int = 0
    capacity_ratio_idx: int = 0
    cross_traffic_level_idx: int = 0
    wifi_extra_delay_ms: float = 0.0
    fiveg_extra_delay_ms: float = 0.0
    wifi_loss_pct: float = 0.0
    fiveg_loss_pct: float = 0.0
    wifi_rate_limit_mbps: Optional[float] = None
    fiveg_rate_limit_mbps: Optional[float] = None

    cross_traffic_mbps: float = 0.0
    cross_traffic_on_wifi: bool = True

    user_data_mode: str = "continuous"
    user_data_mbps: float = 0.5
    bursty_mbit_per_period: float = 10.0
    bursty_period_s: float = 5.0

    label: str = ""

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "scenario_label": self.label,
            "traffic_idx": self.traffic_idx,
            "rtt_preset_idx": self.rtt_preset_idx,
            "loss_pair_idx": self.loss_pair_idx,
            "capacity_ratio_idx": self.capacity_ratio_idx,
            "cross_traffic_level_idx": self.cross_traffic_level_idx,
            "wifi_extra_delay_ms": self.wifi_extra_delay_ms,
            "fiveg_extra_delay_ms": self.fiveg_extra_delay_ms,
            "wifi_loss_pct": self.wifi_loss_pct,
            "fiveg_loss_pct": self.fiveg_loss_pct,
            "wifi_rate_limit_mbps": self.wifi_rate_limit_mbps,
            "fiveg_rate_limit_mbps": self.fiveg_rate_limit_mbps,
            "cross_traffic_mbps": self.cross_traffic_mbps,
            "cross_traffic_on_wifi": self.cross_traffic_on_wifi,
            "user_data_mode": self.user_data_mode,
            "user_data_mbps": self.user_data_mbps,
            "bursty_mbit_per_period": self.bursty_mbit_per_period,
            "bursty_period_s": self.bursty_period_s,
        }


def _resolve_cross_iface(settings: ScenarioSettings, rng: random.Random) -> bool:
    #return True if cross-traffic should be on WiFi (else 5G).
    mode = settings.cross_traffic_iface
    if mode == CrossTrafficIfaceMode.WIFI:
        return True
    if mode == CrossTrafficIfaceMode.FIVEG:
        return False
    return rng.random() < 0.5


def sample_limits(settings: ScenarioSettings, rng: random.Random):
    if settings.capacity_ratios is None:
        return None, None, None
    cap_i = rng.randrange(len(settings.capacity_ratios))
    ratio = settings.capacity_ratios[cap_i]
    w_lim, f_lim = wifi_fiveg_mbps_for_ratio(
        ratio, settings.wifi_cap_mbps, settings.fiveg_cap_mbps
    )
    return cap_i, w_lim, f_lim


def sample_random_index(weights: Iterable[float]):
    weights = np.array(weights)
    p = weights / weights.sum()
    n = weights.size
    return np.random.choice(np.arange(n, dtype=int), p=p).item()


def sample_random_wifi_fiveg_pair_index(pairs: Iterable[WiFiFiveGPair]):
    return sample_random_index(np.array([pair.weight for pair in pairs]))


def sample_random_traffic_index(traffic_iter: Iterable[TrafficConfig]):
    return sample_random_index(np.array([t.weight for t in traffic_iter]))


def sample_config_from_idx(settings: ScenarioSettings, traffic_idx: int, rtt_idx: int, loss_idx: int, sample_warning: bool):
    traffic: TrafficConfig = settings.traffic_tuple[traffic_idx]
    rtt = settings.rtt_pairs[rtt_idx]
    loss = settings.loss_pairs[loss_idx]

    if traffic.is_continuous():
        user_data_mode = "continuous"
        user_data_mbps = traffic.mbit_per_second()
        if sample_warning and not traffic.mbit_per_second.is_value():
            logger.warning("Traffic configuration has been sampled.")
        bursty_mbit_per_period = None
        bursty_period_s = None
    elif traffic.is_bursty():
        user_data_mode = "burst"
        user_data_mbps = 0
        bursty_mbit_per_period = traffic.mbit_per_burst()
        bursty_period_s = traffic.burst_interval_s()
        if sample_warning and (not traffic.mbit_per_burst.is_value() or not traffic.burst_interval_s.is_value()):
            logger.warning("Traffic configuration has been sampled.")
    else:
        raise NotImplementedError()

    rtt_wifi = rtt.wifi()
    if sample_warning and not rtt.wifi.is_value():
        logger.warning("Wi-Fi delay has been sampled.")

    rtt_fiveg = rtt.fiveg()
    if sample_warning and not rtt.fiveg.is_value():
        logger.warning("5G delay has been sampled.")

    loss_wifi = loss.wifi()
    if sample_warning and not loss.wifi.is_value():
        logger.warning("Wi-Fi loss has been sampled.")

    loss_fiveg = loss.fiveg()
    if sample_warning and not loss.fiveg.is_value():
        logger.warning("5G delay has been sampled.")

    scenario_label = ""
    if traffic.label is not None:
        scenario_label += traffic.label
    else:
        scenario_label += f"traffic{traffic_idx}"
    scenario_label += "_"
    if rtt.label is not None:
        scenario_label += rtt.label
    else:
        scenario_label += f"rtt{rtt_idx}"
    scenario_label += "_"
    if loss.label is not None:
        scenario_label += loss.label
    else:
        scenario_label += f"loss{loss_idx}"

    return ScenarioConfig(
        traffic_idx=traffic_idx,
        rtt_preset_idx=rtt_idx,
        loss_pair_idx=loss_idx,
        wifi_extra_delay_ms=rtt_wifi,
        fiveg_extra_delay_ms=rtt_fiveg,
        wifi_loss_pct=loss_wifi,
        fiveg_loss_pct=loss_fiveg,
        user_data_mode=user_data_mode,
        user_data_mbps=user_data_mbps,
        bursty_mbit_per_period=bursty_mbit_per_period,
        bursty_period_s=bursty_period_s,
        label=scenario_label,
    )


def sample_random_config(settings: ScenarioSettings) -> ScenarioConfig:
    return sample_config_from_idx(
        settings=settings,
        traffic_idx=sample_random_traffic_index(settings.traffic_tuple),
        rtt_idx=sample_random_wifi_fiveg_pair_index(settings.rtt_pairs),
        loss_idx=sample_random_wifi_fiveg_pair_index(settings.loss_pairs),
        sample_warning=False
    )


def experiment_config_list(settings: ScenarioSettings) -> List[ScenarioConfig]:
    return list(_iterate_experiment_configs(settings))


def _iterate_experiment_configs(settings: ScenarioSettings) -> Iterator[ScenarioConfig]:
    for t in range(len(settings.traffic_tuple)):
        for r in range(len(settings.rtt_pairs)):
            for l in range(len(settings.loss_pairs)):
                yield sample_config_from_idx(settings, traffic_idx=t, rtt_idx=r, loss_idx=l, sample_warning=True)
