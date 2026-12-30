#!/usr/bin/env python3
import argparse
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("ttf_predictor")

STATUS_STABLE = 0        # flat or decreasing trend
STATUS_TRENDING = 1      # rising toward threshold; ttf_hours > 0
STATUS_EXCEEDED = 2      # already at or above threshold; ttf_hours = 0
STATUS_INSUFFICIENT = 3  # too few valid samples or zero time span


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def query_prometheus_range(
    prom_url: str,
    query: str,
    lookback_hours: float,
    step_seconds: int,
    timeout: int,
) -> list[dict]:
    end_ts = int(time.time())
    start_ts = int(end_ts - lookback_hours * 3600)
    url = f"{prom_url.rstrip('/')}/api/v1/query_range"
    resp = requests.get(
        url,
        params={
            "query": query,
            "start": start_ts,
            "end": end_ts,
            "step": f"{step_seconds}s",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload.get('error', payload)}")
    return payload.get("data", {}).get("result", [])


def compute_ttf(
    raw_values: list[list],
    threshold: float,
    min_points: int,
    min_slope: float,
    smooth_window: int,
    breach_window_hours: float = 0.5,
    min_r2_for_breach: float = 0.0,
) -> dict:
    if not raw_values:
        return {
            "status": STATUS_INSUFFICIENT,
            "current": math.nan,
            "slope": 0.0,
            "r2": 0.0,
            "ttf_hours": -1.0,
            "breach_imminent": 0,
            "points": 0,
        }

    df = pd.DataFrame(raw_values, columns=["ts", "val"])
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna().sort_values("ts")

    if len(df) < min_points:
        current = float(df["val"].iloc[-1]) if len(df) else math.nan
        return {
            "status": STATUS_INSUFFICIENT,
            "current": current,
            "slope": 0.0,
            "r2": 0.0,
            "ttf_hours": -1.0,
            "breach_imminent": 0,
            "points": len(df),
        }

    if smooth_window > 1:
        df["smooth"] = df["val"].rolling(window=smooth_window, min_periods=1).median()
    else:
        df["smooth"] = df["val"]

    # Elapsed hours avoids floating-point precision loss from raw Unix timestamps
    t_hours = (df["ts"].to_numpy(dtype=float) - float(df["ts"].iloc[0])) / 3600.0
    y = df["smooth"].to_numpy(dtype=float)
    current = float(df["val"].iloc[-1])

    if np.ptp(t_hours) <= 0:
        return {
            "status": STATUS_INSUFFICIENT,
            "current": current,
            "slope": 0.0,
            "r2": 0.0,
            "ttf_hours": -1.0,
            "breach_imminent": 0,
            "points": len(df),
        }

    if current >= threshold:
        return {
            "status": STATUS_EXCEEDED,
            "current": current,
            "slope": 0.0,
            "r2": 1.0,
            "ttf_hours": 0.0,
            "breach_imminent": 1,
            "points": len(df),
        }

    res = stats.linregress(t_hours, y)
    slope = 0.0 if math.isnan(res.slope) else float(res.slope)
    r2 = 0.0 if math.isnan(res.rvalue) else float(res.rvalue ** 2)

    if slope <= min_slope:
        return {
            "status": STATUS_STABLE,
            "current": current,
            "slope": slope,
            "r2": r2,
            "ttf_hours": -1.0,
            "breach_imminent": 0,
            "points": len(df),
        }

    ttf_hours = float((threshold - current) / slope)
    breach_imminent = 1 if (ttf_hours <= breach_window_hours and r2 >= min_r2_for_breach) else 0
    return {
        "status": STATUS_TRENDING,
        "current": current,
        "slope": slope,
        "r2": r2,
        "ttf_hours": ttf_hours,
        "breach_imminent": breach_imminent,
        "points": len(df),
    }


def make_target_label(resource_name: str, labels: dict) -> str:
    if resource_name == "disk":
        return labels.get("mountpoint", "unknown")
    return "system"


def build_registry() -> tuple[CollectorRegistry, dict[str, Gauge]]:
    registry = CollectorRegistry()
    lbls = ["instance", "resource", "target"]
    gauges = {
        "current": Gauge("ttf_current_usage_percent", "Latest observed resource usage percentage", lbls, registry=registry),
        "slope": Gauge("ttf_slope_percent_per_hour", "Linear trend slope in percentage points per hour", lbls, registry=registry),
        "r2": Gauge("ttf_fit_r_squared", "Coefficient of determination (R^2) of the linear trend fit", lbls, registry=registry),
        "ttf_hours": Gauge("ttf_predicted_hours", "Predicted hours until threshold (-1 if not rising toward threshold)", lbls, registry=registry),
        "status": Gauge("ttf_prediction_status", "0=stable_or_decreasing, 1=trending, 2=exceeded, 3=insufficient_data", lbls, registry=registry),
        "breach_imminent": Gauge("ttf_breach_imminent", "1 if exceeded or predicted to breach within breach_window_minutes, else 0", lbls, registry=registry),
        "threshold": Gauge("ttf_threshold_percent", "Configured exhaustion threshold percentage", lbls, registry=registry),
        "breach_window_min": Gauge("ttf_breach_window_minutes", "Configured breach prediction window in minutes", [], registry=registry),
        "last_run": Gauge("ttf_last_run_timestamp_seconds", "Unix timestamp of last predictor run", [], registry=registry),
    }
    return registry, gauges


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute resource TTF predictions from Prometheus and push to Pushgateway.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")), help="Path to config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Compute and print predictions without pushing to Pushgateway")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    prom_url = cfg["prometheus"]["url"]
    timeout = int(cfg["prometheus"].get("timeout_seconds", 10))
    lookback_hours = float(cfg["prediction"]["lookback_hours"])
    step_seconds = int(cfg["prediction"]["step_seconds"])
    min_points = int(cfg["prediction"]["min_points"])
    min_slope = float(cfg["prediction"]["min_slope_pct_per_hour"])
    smooth_window = int(cfg["prediction"].get("smooth_window", 3))
    breach_window_minutes = float(cfg["prediction"].get("breach_window_minutes", 30))
    breach_window_hours = breach_window_minutes / 60.0
    min_r2_for_breach = float(cfg["prediction"].get("min_r2_for_breach", 0.0))

    registry, gauges = build_registry()
    status_names = {
        STATUS_STABLE: "STABLE",
        STATUS_TRENDING: "TRENDING",
        STATUS_EXCEEDED: "EXCEEDED",
        STATUS_INSUFFICIENT: "INSUFFICIENT",
    }

    total_series = 0
    for resource_name, spec in cfg["metrics"].items():
        query = spec["query"]
        threshold = float(spec["threshold_percent"])
        log.info("Querying Prometheus for '%s' (lookback=%sh, step=%ss)", resource_name, lookback_hours, step_seconds)
        series_list = query_prometheus_range(prom_url, query, lookback_hours, step_seconds, timeout)

        if not series_list:
            log.warning("No series returned for '%s'", resource_name)
            continue

        for series in series_list:
            labels = series.get("metric", {})
            instance = labels.get("instance", "unknown")
            target = make_target_label(resource_name, labels)
            result = compute_ttf(
                series.get("values", []),
                threshold,
                min_points,
                min_slope,
                smooth_window,
                breach_window_hours=breach_window_hours,
                min_r2_for_breach=min_r2_for_breach,
            )
            total_series += 1
            ttf_str = f"{result['ttf_hours']:.1f}h" if result["ttf_hours"] >= 0 else "N/A"

            log.info(
                "%s | %s | %s | current=%.2f%% | slope=%+.4f%%/h | R2=%.3f | ttf=%s | status=%s | breach=%s (n=%d)",
                resource_name,
                instance,
                target,
                result["current"],
                result["slope"],
                result["r2"],
                ttf_str,
                status_names[result["status"]],
                "YES" if result["breach_imminent"] else "NO",
                result["points"],
            )

            if not math.isnan(result["current"]):
                gauges["current"].labels(instance, resource_name, target).set(result["current"])
            gauges["slope"].labels(instance, resource_name, target).set(result["slope"])
            gauges["r2"].labels(instance, resource_name, target).set(result["r2"])
            gauges["ttf_hours"].labels(instance, resource_name, target).set(result["ttf_hours"])
            gauges["status"].labels(instance, resource_name, target).set(result["status"])
            gauges["breach_imminent"].labels(instance, resource_name, target).set(result["breach_imminent"])
            gauges["threshold"].labels(instance, resource_name, target).set(threshold)

    if total_series == 0:
        log.error("No metric series were processed; skipping Pushgateway push.")
        return 1

    gauges["breach_window_min"].set(breach_window_minutes)
    gauges["last_run"].set_to_current_time()

    if args.dry_run:
        log.info("Dry run complete (%d series evaluated). Nothing pushed.", total_series)
        return 0

    pg_url = cfg["pushgateway"]["url"]
    pg_job = cfg["pushgateway"]["job"]
    pg_timeout = int(cfg["pushgateway"].get("timeout_seconds", 10))
    push_to_gateway(pg_url, job=pg_job, registry=registry, timeout=pg_timeout)
    log.info("Pushed %d series to Pushgateway (%s, job=%s).", total_series, pg_url, pg_job)
    return 0


if __name__ == "__main__":
    sys.exit(main())
