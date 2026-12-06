"""Production inference & insight engine for the Home Energy Assistant."""

from itertools import combinations
from pathlib import Path
from typing import Optional
import math
import joblib
import numpy as np
import pandas as pd

import appliance_features  # noqa: F401 - required for pipeline unpickling

_DEFAULT_BUNDLE = Path(__file__).with_name("appliance_model_bundle.joblib")
_CACHE = {}

# Dataset median reference home used as a neutral baseline for driver attribution
_BASELINE_SENSORS = {
    "T1": 21.6,
    "RH_1": 39.7,
    "T2": 20.0,
    "RH_2": 40.5,
    "T_out": 6.9,
    "RH_out": 83.7,
}
_BASELINE_HOURS = (3.0, 9.0, 15.0, 21.0)
_BASELINE_DOW = 2  # Wednesday (neutral mid-week)

_DRIVER_GROUPS = [
    ("Time of Day", ("hour", "day_of_week")),
    ("Kitchen Climate", ("T1", "RH_1")),
    ("Living Room Climate", ("T2", "RH_2")),
    ("Outdoor Weather", ("T_out", "RH_out")),
]


def load_bundle(bundle_path: Path = _DEFAULT_BUNDLE) -> dict:
    """Load and cache the serialized model bundle."""
    key = str(Path(bundle_path).resolve())
    if key not in _CACHE:
        _CACHE[key] = joblib.load(bundle_path)
    return _CACHE[key]


def _parse_time(
    timestamp: Optional[str],
    hour: Optional[float],
    day_of_week: Optional[int],
) -> tuple[float, int]:
    if timestamp is not None:
        dt = pd.to_datetime(timestamp)
        return float(dt.hour + dt.minute / 60.0), int(dt.dayofweek)
    if hour is not None and day_of_week is not None:
        return float(hour) % 24.0, int(day_of_week) % 7
    raise ValueError("Provide either 'timestamp' or both 'hour' and 'day_of_week'.")


def _predict_batch(bundle: dict, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return (typical_wh, expected_wh) arrays for a batch of raw input rows."""
    df = pd.DataFrame(rows)
    typical = np.clip(bundle["pipeline"].predict(df), 0.0, None)
    smear = float(bundle["smear_factor"])
    expected = np.clip((typical + 1.0) * smear - 1.0, 0.0, None)
    return typical, expected


def _band_info(typical_wh: float, thresholds: tuple[float, float]) -> tuple[str, str]:
    low_cut, high_cut = thresholds
    if typical_wh < low_cut:
        return "Baseline", "Low"
    if typical_wh < high_cut:
        return "Moderate", "Normal"
    return "Spike", "High"

_NEUTRAL_WATTS = 15
_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _fmt_hour(hour: float) -> str:
    total_mins = round(hour * 60) % (24 * 60)
    hh, mm = divmod(total_mins, 60)
    return f"{hh:02d}:{mm:02d}"


def _describe_climate(
    label: str,
    temp: float,
    base_temp: float,
    rh: float,
    base_rh: float,
) -> tuple[str, bool]:
    """Return (factual condition summary, differs_from_baseline)."""
    dt = temp - base_temp
    drh = rh - base_rh
    parts = []

    if abs(dt) >= 1.0:
        word = "warmer" if dt > 0 else "cooler"
        parts.append(f"{word} ({temp:.1f}°C vs {base_temp:.1f}°C typical)")
    if abs(drh) >= 4.0:
        word = "more humid" if drh > 0 else "drier"
        parts.append(f"{word} ({rh:.0f}% vs {base_rh:.0f}% typical)")

    if not parts:
        return f"{label} near typical ({temp:.1f}°C, {rh:.0f}% RH)", False
    return f"{label} is {' and '.join(parts)}", True


def _driver_note(name: str, impact_watts: float, current_row: dict) -> str:
    watts = round(impact_watts)
    if abs(watts) <= _NEUTRAL_WATTS:
        return "Minimal impact near typical baseline conditions"

    effect = (
        f"adds ~{watts:,} W to the estimate"
        if watts > 0
        else f"reduces the estimate by ~{abs(watts):,} W"
    )

    if name == "Time of Day":
        h = current_row["hour"]
        dow = current_row["day_of_week"]
        day_label = _DAY_NAMES[dow]
        day_type = "weekend" if dow >= 5 else "weekday"
        time_str = _fmt_hour(h)

        if 6 <= h < 11:
            period = "Morning"
        elif 11 <= h < 17:
            period = "Daytime"
        elif 17 <= h < 22:
            period = "Evening"
        else:
            period = "Overnight"

        return f"{period} {day_type} ({day_label} {time_str}) {effect}"

    climate_map = {
        "Kitchen Climate": ("Kitchen", "T1", "RH_1"),
        "Living Room Climate": ("Living room", "T2", "RH_2"),
        "Outdoor Weather": ("Outdoors", "T_out", "RH_out"),
    }
    label, t_col, rh_col = climate_map[name]
    cond, differs = _describe_climate(
        label,
        current_row[t_col],
        _BASELINE_SENSORS[t_col],
        current_row[rh_col],
        _BASELINE_SENSORS[rh_col],
    )

    if not differs:
        return f"{cond}, but interaction with other conditions {effect}"
    return f"{cond}; {effect}"


def _compute_drivers(bundle: dict, current_row: dict) -> list[dict]:
    """Exact 4-group Shapley attribution in Watts against a neutral home baseline."""
    n_groups = len(_DRIVER_GROUPS)
    coalitions = [
        mask for r in range(n_groups + 1)
        for mask in combinations(range(n_groups), r)
    ]

    batch_rows = []
    for base_h in _BASELINE_HOURS:
        base_row = {**_BASELINE_SENSORS, "hour": base_h, "day_of_week": _BASELINE_DOW}
        for mask in coalitions:
            merged = dict(base_row)
            for g_idx in mask:
                for col in _DRIVER_GROUPS[g_idx][1]:
                    merged[col] = current_row[col]
            batch_rows.append(merged)

    _, expected_wh = _predict_batch(bundle, batch_rows)
    watts_grid = (expected_wh * 6.0).reshape(len(_BASELINE_HOURS), len(coalitions))
    v = dict(zip(coalitions, watts_grid.mean(axis=0)))

    fact = math.factorial
    results = []
    for i, (group_name, _) in enumerate(_DRIVER_GROUPS):
        others = [j for j in range(n_groups) if j != i]
        phi = 0.0
        for r in range(n_groups):
            weight = fact(r) * fact(n_groups - r - 1) / fact(n_groups)
            for sub in combinations(others, r):
                with_i = tuple(sorted(sub + (i,)))
                phi += weight * (v[with_i] - v[sub])
        impact_w = round(float(phi))
        results.append({
            "factor": group_name,
            "impact_watts": impact_w,
            "direction": (
                "up" if impact_w > _NEUTRAL_WATTS
                else ("down" if impact_w < -_NEUTRAL_WATTS else "neutral")
            ),
            "note": _driver_note(group_name, phi, current_row),
        })

    results.sort(key=lambda item: abs(item["impact_watts"]), reverse=True)
    return results


def _build_24h_outlook(
    bundle: dict,
    base_sensors: dict,
    day_of_week: int,
    tariff_per_kwh: float,
    peak_tariff_per_kwh: float,
) -> dict:
    """Predict all 24 hours of the selected day and locate quietest/busiest 3-hour windows."""
    rows_24 = [
        {**base_sensors, "hour": float(h), "day_of_week": int(day_of_week)}
        for h in range(24)
    ]
    typical_arr, expected_arr = _predict_batch(bundle, rows_24)
    thresholds = bundle["band_thresholds"]

    hourly = []
    for h in range(24):
        _, status = _band_info(float(typical_arr[h]), thresholds)
        watts = float(expected_arr[h]) * 6.0
        hourly.append({
            "hour": h,
            "label": f"{h:02d}:00",
            "watts": round(watts),
            "kw": round(watts / 1000.0, 2),
            "status": status,
        })

    watts_24 = [item["watts"] for item in hourly]
    win_avgs = [
        (h, float(np.mean([watts_24[(h + k) % 24] for k in range(3)])))
        for h in range(24)
    ]
    best_start, best_avg = min(win_avgs, key=lambda x: x[1])
    peak_start, peak_avg = max(win_avgs, key=lambda x: x[1])

    def _fmt_window(start_h: int) -> str:
        return f"{start_h:02d}:00 - {(start_h + 3) % 24:02d}:00"

    # Typical heavy appliance cycle (washer/dishwasher/dryer ≈ 2.0 kWh)
    cycle_kwh = 2.0
    rate_diff = max(0.0, peak_tariff_per_kwh - tariff_per_kwh)
    savings_per_cycle = cycle_kwh * rate_diff
    load_drop_pct = round(100.0 * (peak_avg - best_avg) / max(peak_avg, 1.0))

    return {
        "hourly": hourly,
        "daily_kwh": round(sum(watts_24) / 1000.0, 2),
        "best_window": {
            "label": _fmt_window(best_start),
            "start_hour": best_start,
            "avg_watts": round(best_avg),
        },
        "peak_window": {
            "label": _fmt_window(peak_start),
            "start_hour": peak_start,
            "avg_watts": round(peak_avg),
        },
        "shift_savings": {
            "cycle_kwh": cycle_kwh,
            "per_cycle": round(savings_per_cycle, 2),
            "monthly_20_cycles": round(savings_per_cycle * 20.0, 2),
            "peak_load_drop_pct": int(load_drop_pct),
        },
    }


def _check_meter(
    bundle: dict,
    typical_wh: float,
    expected_wh: float,
    actual_watts: Optional[float],
    actual_wh_10min: Optional[float],
) -> Optional[dict]:
    """Compare an optional live meter reading against the expected normal range."""
    if actual_watts is None and actual_wh_10min is None:
        return None

    actual_w = float(actual_watts) if actual_watts is not None else float(actual_wh_10min) * 6.0
    if actual_w < 0:
        raise ValueError("Meter reading cannot be negative.")
    expected_w = max(expected_wh * 6.0, 1.0)

    # Derive log-space spread directly from the bundle's OOF Duan smearing factor
    smear = max(float(bundle["smear_factor"]), 1.02)
    sigma = math.sqrt(max(2.0 * math.log(smear), 0.05))

    low_wh = max(0.0, (typical_wh + 1.0) * math.exp(-1.0 * sigma) - 1.0)
    high_wh = max(0.0, (typical_wh + 1.0) * math.exp(1.0 * sigma) - 1.0)
    alert_wh = max(0.0, (typical_wh + 1.0) * math.exp(1.5 * sigma) - 1.0)

    low_w, high_w, alert_w = round(low_wh * 6.0), round(high_wh * 6.0), round(alert_wh * 6.0)
    ratio = round(actual_w / expected_w, 2)

    if actual_w >= alert_w:
        status = "Unusually High"
        message = (
            f"Your meter ({round(actual_w):,} W) is {ratio:.1f}x higher than expected "
            f"(usual range {low_w:,}-{high_w:,} W). Check for an appliance left running or a faulty device."
        )
    elif actual_w > high_w:
        status = "Slightly Elevated"
        message = (
            f"Your meter ({round(actual_w):,} W) is above the usual range ({low_w:,}-{high_w:,} W). "
            f"A high-power appliance (oven, kettle, washer, or heater) is likely running."
        )
    elif actual_w < low_w:
        status = "Lower Than Usual"
        message = (
            f"Your meter ({round(actual_w):,} W) is below the usual range ({low_w:,}-{high_w:,} W) — "
            f"your home is running lighter than expected."
        )
    else:
        status = "Normal"
        message = (
            f"Your meter ({round(actual_w):,} W) is right inside the usual range ({low_w:,}-{high_w:,} W)."
        )

    return {
        "actual_watts": round(actual_w),
        "expected_watts": round(expected_w),
        "normal_range_watts": [low_w, high_w],
        "ratio_to_expected": ratio,
        "status": status,
        "message": message,
    }


def predict_appliance_load(
    T1: float,
    RH_1: float,
    T2: float,
    RH_2: float,
    T_out: float,
    RH_out: float,
    timestamp: Optional[str] = None,
    hour: Optional[float] = None,
    day_of_week: Optional[int] = None,
    bundle_path: Path = _DEFAULT_BUNDLE,
) -> dict:
    """Core single-point prediction (backward-compatible)."""
    bundle = load_bundle(bundle_path)
    h, dow = _parse_time(timestamp, hour, day_of_week)
    row = {
        "T1": float(T1),
        "RH_1": float(RH_1),
        "T2": float(T2),
        "RH_2": float(RH_2),
        "T_out": float(T_out),
        "RH_out": float(RH_out),
        "hour": h,
        "day_of_week": dow,
    }
    typical_arr, expected_arr = _predict_batch(bundle, [row])
    typical_wh = float(typical_arr[0])
    expected_wh = float(expected_arr[0])
    estimated_kw = (expected_wh * 6.0) / 1000.0
    band, _ = _band_info(typical_wh, bundle["band_thresholds"])

    return {
        "typical_wh_10min": round(typical_wh, 2),
        "expected_wh_10min": round(expected_wh, 2),
        "estimated_kw": round(estimated_kw, 3),
        "load_band": band,
        "model_name": bundle["model_name"],
    }


def analyze_home_energy(
    T1: float,
    RH_1: float,
    T2: float,
    RH_2: float,
    T_out: float,
    RH_out: float,
    timestamp: Optional[str] = None,
    hour: Optional[float] = None,
    day_of_week: Optional[int] = None,
    actual_watts: Optional[float] = None,
    actual_wh_10min: Optional[float] = None,
    tariff_per_kwh: float = 0.15,
    peak_tariff_per_kwh: float = 0.25,
    co2_kg_per_kwh: float = 0.42,
    bundle_path: Path = _DEFAULT_BUNDLE,
) -> dict:
    """Full decision-support report: status, 24h outlook, drivers, cost/CO2, and meter check."""
    bundle = load_bundle(bundle_path)
    h, dow = _parse_time(timestamp, hour, day_of_week)

    base_sensors = {
        "T1": float(T1),
        "RH_1": float(RH_1),
        "T2": float(T2),
        "RH_2": float(RH_2),
        "T_out": float(T_out),
        "RH_out": float(RH_out),
    }
    current_row = {**base_sensors, "hour": h, "day_of_week": dow}

    typical_arr, expected_arr = _predict_batch(bundle, [current_row])
    typical_wh = float(typical_arr[0])
    expected_wh = float(expected_arr[0])
    current_watts = expected_wh * 6.0
    band, status = _band_info(typical_wh, bundle["band_thresholds"])

    schedule = _build_24h_outlook(
        bundle, base_sensors, dow, float(tariff_per_kwh), float(peak_tariff_per_kwh)
    )
    drivers = _compute_drivers(bundle, current_row)
    meter_check = _check_meter(bundle, typical_wh, expected_wh, actual_watts, actual_wh_10min)

    hourly_watts = [pt["watts"] for pt in schedule["hourly"]]
    day_percentile = round(100.0 * sum(w <= current_watts for w in hourly_watts) / len(hourly_watts))

    daily_kwh = schedule["daily_kwh"]
    monthly_kwh = round(daily_kwh * 30.0, 1)
    monthly_cost = round(monthly_kwh * float(tariff_per_kwh), 2)
    monthly_co2_kg = round(monthly_kwh * float(co2_kg_per_kwh), 1)

    best_win = schedule["best_window"]["label"]
    best_start = schedule["best_window"]["start_hour"]
    peak_win = schedule["peak_window"]["label"]
    save_mo = schedule["shift_savings"]["monthly_20_cycles"]
    delay_hint = " (using delay start)" if best_start < 6 else ""

    if status == "High":
        headline = f"High home energy demand right now (~{round(current_watts):,} W)."
        tip = (
            f"Run heavy appliances like laundry or dishwasher during {best_win}{delay_hint} "
            f"to avoid peak hours ({peak_win}) and save roughly {save_mo:.2f}/month on peak rates."
            if save_mo > 0
            else f"Delay heavy appliances until {best_win}{delay_hint} to avoid your busiest window ({peak_win})."
        )
    elif status == "Normal":
        headline = f"Normal home energy demand right now (~{round(current_watts):,} W)."
        tip = (
            f"Busiest window today is {peak_win}. Best low-load window for heavy appliances is {best_win}{delay_hint}."
        )
    else:
        headline = f"Low home energy demand right now (~{round(current_watts):,} W)."
        tip = (
            f"Good time to run laundry or a dishwasher before demand climbs around {peak_win}."
        )

    return {
        "summary": {
            "status": status,
            "load_band": band,
            "estimated_watts": round(current_watts),
            "estimated_kw": round(current_watts / 1000.0, 2),
            "typical_wh_10min": round(typical_wh, 2),
            "expected_wh_10min": round(expected_wh, 2),
            "day_percentile": int(day_percentile),
            "daily_kwh": daily_kwh,
            "monthly_kwh": monthly_kwh,
            "monthly_cost": monthly_cost,
            "monthly_co2_kg": monthly_co2_kg,
            "headline": headline,
            "tip": tip,
            "model_name": bundle["model_name"],
        },
        "drivers": drivers,
        "schedule_24h": schedule,
        "meter_check": meter_check,
    }