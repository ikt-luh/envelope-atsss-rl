# structured scenario dimensions: traffic classes, RTT presets, loss, capacity, cross-traffic.

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import logging

logger = logging.getLogger(__name__)


class CapacityRatio(str, Enum):
    R1_1 = "1:1"
    R1_2 = "1:2"
    R1_5 = "1:5"


class CrossTrafficIfaceMode(str, Enum):
    WIFI = "wifi"
    FIVEG = "fiveg"
    RANDOM = "random"


@dataclass(frozen=True)
class ValueOrRange:
    value: Optional[float] = None
    range_from: Optional[float] = None
    range_to: Optional[float] = None

    def __post_init__(self):
        self.check()

    def check(self):
        assert (self.value is not None) or (self.range_from is not None and self.range_to is not None)
        if self.value is None:
            assert self.range_to >= self.range_from

    def is_value(self):
        return self.value is not None

    def __call__(self, *args, **kwds):
        if self.value is not None:
            return self.value
        return np.random.rand() * (self.range_to - self.range_from) + self.range_from


@dataclass
class WiFiFiveGPair:
    wifi: ValueOrRange
    fiveg: ValueOrRange
    weight: float = 1.0
    label: Optional[str] = None


@dataclass
class TrafficConfig:
    mbit_per_second: Optional[ValueOrRange]
    mbit_per_burst: Optional[ValueOrRange]
    burst_interval_s: Optional[ValueOrRange]
    weight: float = 1.0
    label: Optional[str] = None

    def check(self):
        if (
            (self.mbit_per_burst is not None and self.mbit_per_second is not None) or
            (self.mbit_per_burst is None and self.mbit_per_second is None)
        ):
            raise ValueError("Exactly one of `mbit_per_burst` or `mbit_per_second` must be specified.")

        if self.mbit_per_burst is not None and self.burst_interval_s is None:
            raise ValueError("For bursty traffic, `burst_interval_s` must be specified.")

    def is_bursty(self):
        return self.mbit_per_burst is not None

    def is_continuous(self):
        return self.mbit_per_second is not None


DEFAULT_LOSS_PAIRS: Tuple[WiFiFiveGPair] = (
    WiFiFiveGPair(wifi=ValueOrRange(value=0.0), fiveg=ValueOrRange(value=0.0)),
)

DEFAULT_RTT_PAIRS: Tuple[WiFiFiveGPair] = (
    WiFiFiveGPair(wifi=ValueOrRange(value=0.0), fiveg=ValueOrRange(value=0.0)),
)

DEFAULT_TRAFFIC_TUPLE: Tuple[TrafficConfig] = ()

DEFAULT_CROSS_TRAFFIC_LEVELS: Tuple[float] = ()
DEFAULT_CAPACITY_RATIOS: Tuple[float] = ()


@dataclass
class ScenarioSettings:
    # loaded from YAML + env overrides.
    mpquic_fifo_input_path: str = os.getenv("TESTBED_UE_FIFO_INPUT_PATH", "/tmp/fifo_input")
    wifi_iface: str = os.getenv("PMF_UE_WIFI_IFACE", os.getenv("TESTBED_SCENARIO_WIFI_IFACE", ""))
    fiveg_iface: str = os.getenv("PMF_UE_5G_IFACE", os.getenv("TESTBED_SCENARIO_5G_IFACE", ""))
    ane_ip: str = os.getenv("SCENARIO_ANE_IP", os.getenv("TESTBED_SCENARIO_ANE_IP", ""))
    wifi_cap_mbps: float = 200.0
    fiveg_cap_mbps: float = 60.0
    cross_traffic_bottleneck_mbps: Optional[float] = None
    cross_traffic_port: int = 5201
    cross_traffic_iface: CrossTrafficIfaceMode = CrossTrafficIfaceMode.RANDOM
    # number of RL agent episodes per config
    dry_run: bool = False
    # RTT: three levels as extra delay (ms) on WiFi / 5G (from ping + design).
    rtt_pairs: Tuple[WiFiFiveGPair] = DEFAULT_RTT_PAIRS
    loss_pairs: Tuple[WiFiFiveGPair] = DEFAULT_LOSS_PAIRS
    traffic_tuple: Tuple[TrafficConfig] = DEFAULT_TRAFFIC_TUPLE
    cross_traffic_levels: Tuple[float] = DEFAULT_CROSS_TRAFFIC_LEVELS
    capacity_ratios: Tuple[CapacityRatio] = DEFAULT_CAPACITY_RATIOS
    # if set, used for iperf3 -B; otherwise resolved via `ip` on the UE.
    wifi_bind_ip: Optional[str] = None
    fiveg_bind_ip: Optional[str] = None


def wifi_fiveg_mbps_for_ratio(
    ratio: CapacityRatio,
    wifi_cap: float,
    fiveg_cap: float,
) -> Tuple[Optional[float], Optional[float]]:
    if ratio == CapacityRatio.R1_1:
        return (min(fiveg_cap, wifi_cap), None)
    if ratio == CapacityRatio.R1_2:
        return (2.0 * fiveg_cap, None)
    if ratio == CapacityRatio.R1_5:
        return (None, wifi_cap / 5.0)
    return (None, None)


def _parse_value_or_range(raw: Any) -> ValueOrRange:
    if isinstance(raw, (list, tuple)):
        assert len(raw) == 2, f"Provided value or range {raw} could not be parsed. Please provide either a value '4' or a range '[0, 20]'."
        return ValueOrRange(range_from=float(raw[0]), range_to=float(raw[1]))

    return ValueOrRange(value=float(raw))


def _parse_wifi_fiveg_pairs(raw: Any) -> Tuple[WiFiFiveGPair, ...]:
    if not raw:
        return None
    out: List[WiFiFiveGPair] = []
    for item in raw:
        if isinstance(item, dict):
            weight = float(item["weight"]) if "weight" in item else 1
            label = str(item["label"]) if "label" in item else None
            out.append(
                WiFiFiveGPair(
                    wifi=_parse_value_or_range(item["wifi"]),
                    fiveg=_parse_value_or_range(item["fiveg"]),
                    weight=weight,
                    label=label
                )
            )
        else:
            raise ValueError(f"Could not parse WifiFiveGPair {raw}")
    return tuple(out)


def _parse_traffic_config(raw: Any) -> Tuple[TrafficConfig]:
    if not raw:
        return None
    out: List[TrafficConfig] = []
    for item in raw:
        if isinstance(item, dict):
            weight = float(item["weight"]) if "weight" in item else 1
            label = str(item["label"]) if "label" in item else None
            mbit_per_second = _parse_value_or_range(item["mbit_per_second"]) if "mbit_per_second" in item else None
            mbit_per_burst = _parse_value_or_range(item["mbit_per_burst"]) if "mbit_per_burst" in item else None
            burst_interval_s = _parse_value_or_range(item["burst_interval_s"]) if "burst_interval_s" in item else None
            out.append(
                TrafficConfig(
                    mbit_per_second=mbit_per_second,
                    mbit_per_burst=mbit_per_burst,
                    burst_interval_s=burst_interval_s,
                    weight=weight,
                    label=label
                )
            )
        else:
            raise ValueError(f"Could not parse TrafficConfig {raw}")
    return tuple(out)


def _parse_cross_iface(s: Any) -> CrossTrafficIfaceMode:
    if s is None:
        return CrossTrafficIfaceMode.RANDOM
    v = str(s).lower().strip()
    if v == "wifi":
        return CrossTrafficIfaceMode.WIFI
    if v == "fiveg":
        return CrossTrafficIfaceMode.FIVEG
    return CrossTrafficIfaceMode.RANDOM


def load_scenario_settings(data: Dict[str, Any]) -> ScenarioSettings:
    cb = data.get("cross_traffic_bottleneck_mbps")

    return ScenarioSettings(
        wifi_iface=str(data.get("wifi_iface", ScenarioSettings.wifi_iface)),
        fiveg_iface=str(data.get("fiveg_iface", ScenarioSettings.fiveg_iface)),
        ane_ip=str(data.get("ane_ip", ScenarioSettings.ane_ip)),
        wifi_cap_mbps=float(data.get("wifi_cap_mbps", 200)),
        fiveg_cap_mbps=float(data.get("fiveg_cap_mbps", 60)),
        cross_traffic_bottleneck_mbps=float(cb) if cb is not None else None,
        cross_traffic_port=int(data.get("cross_traffic_port", 5201)),
        cross_traffic_iface=_parse_cross_iface(data.get("cross_traffic_iface")),
        dry_run=bool(data.get("dry_run", False)),
        rtt_pairs=_parse_wifi_fiveg_pairs(data.get("rtt_pairs")),
        loss_pairs=_parse_wifi_fiveg_pairs(data.get("loss_pairs")),
        traffic_tuple=_parse_traffic_config(data.get("traffic")),
        cross_traffic_levels=tuple(
            float(x) for x in data.get("cross_traffic_levels", DEFAULT_CROSS_TRAFFIC_LEVELS)
        ),
        capacity_ratios=tuple(
            CapacityRatio(str(x)) for x in data.get("capacity_ratios", ["1:1", "1:2", "1:5"])
        ) if data.get("capacity_ratios") else None,
        wifi_bind_ip=(str(data["wifi_bind_ip"]) if data.get("wifi_bind_ip") else None),
        fiveg_bind_ip=(str(data["fiveg_bind_ip"]) if data.get("fiveg_bind_ip") else None),
    )


def cross_traffic_bottleneck_mbps(settings: ScenarioSettings) -> float:
    if settings.cross_traffic_bottleneck_mbps is not None:
        return float(settings.cross_traffic_bottleneck_mbps)
    return min(settings.wifi_cap_mbps, settings.fiveg_cap_mbps)
