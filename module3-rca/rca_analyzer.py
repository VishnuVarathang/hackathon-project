#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Literal

import requests
import yaml
from google import genai
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("module3_rca")

HIGH_RISK_CATEGORIES = {
    "CONFIG_DRIFT",
    "MEMORY_LEAK",
    "RESOURCE_EXHAUSTION",
    "UNKNOWN",
}

SYSTEM_INSTRUCTION = """You are an SRE Root-Cause Analysis engine for Linux EC2 worker nodes.
Analyze the provided Prometheus TTF prediction metrics and recent journalctl logs from Loki.

Classification rules:
- DISK_FULL_LOG_BLOAT: Disk filling up from logs, cache, temp files, or archive bloat. Usually LOW risk.
- SERVICE_CRASH: A single non-critical service stopped, exited, or failed to restart. Usually LOW risk.
- CONFIG_DRIFT: Unexpected configuration changes, permission/syntax errors, or mismatched parameters. Always HIGH risk.
- MEMORY_LEAK: Steadily climbing memory consumption, OOM killer events, or runaway heap growth. Always HIGH risk.
- RESOURCE_EXHAUSTION: Severe CPU/memory/inode exhaustion affecting node stability without simple log cleanup. Always HIGH risk.
- UNKNOWN: Logs do not provide clear evidence for a safe automated fix. Always HIGH risk.

Routing rules:
- risk_level="LOW" maps to next_step="GITOPS_REMEDIATION_4B" (pre-approved Puppet manifest).
- risk_level="HIGH" maps to next_step="EMAIL_APPROVAL_4A" (requires human 1-click approval).

Base your answer strictly on the metrics and logs provided. Do not invent file paths or PIDs not seen in the logs."""


class RootCauseReport(BaseModel):
    error_signature: str = Field(
        description="Short normalized error signature (e.g., 'DISK_TEMP_BLOAT' or 'SYSTEMD_UNIT_FAILED')."
    )
    error_category: Literal[
        "DISK_FULL_LOG_BLOAT",
        "SERVICE_CRASH",
        "CONFIG_DRIFT",
        "MEMORY_LEAK",
        "RESOURCE_EXHAUSTION",
        "UNKNOWN",
    ]
    risk_level: Literal["LOW", "HIGH"]
    next_step: Literal["GITOPS_REMEDIATION_4B", "EMAIL_APPROVAL_4A"]
    root_cause_summary: str = Field(
        description="Concise 1-3 sentence explanation of the root cause tied to the metrics and logs."
    )
    evidence_from_logs: list[str] = Field(
        description="Up to 5 short verbatim snippets or observations from the supplied logs."
    )
    recommended_action: str = Field(
        description="Specific next action (e.g., archive old logs / restart unit, or escalate for engineer approval)."
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0."
    )


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prom_instant(prom_url: str, query: str, timeout: int) -> list[dict]:
    resp = requests.get(
        f"{prom_url.rstrip('/')}/api/v1/query",
        params={"query": query},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus error: {payload}")
    return payload.get("data", {}).get("result", [])


def get_single_value(prom_url: str, metric: str, labels: dict, timeout: int) -> float | None:
    matcher = ",".join(f'{k}="{v}"' for k, v in labels.items())
    results = prom_instant(prom_url, f"{metric}{{{matcher}}}", timeout)
    if not results:
        return None
    try:
        return float(results[0]["value"][1])
    except (KeyError, ValueError, IndexError):
        return None


def build_metric_context(cfg: dict, selector: dict) -> dict:
    prom_url = cfg["prometheus"]["url"]
    timeout = int(cfg["prometheus"].get("timeout_seconds", 10))
    return {
        **selector,
        "current_usage_percent": get_single_value(prom_url, "ttf_current_usage_percent", selector, timeout),
        "slope_percent_per_hour": get_single_value(prom_url, "ttf_slope_percent_per_hour", selector, timeout),
        "ttf_predicted_hours": get_single_value(prom_url, "ttf_predicted_hours", selector, timeout),
        "fit_r_squared": get_single_value(prom_url, "ttf_fit_r_squared", selector, timeout),
        "threshold_percent": get_single_value(prom_url, "ttf_threshold_percent", selector, timeout),
    }


def fetch_imminent_breaches(cfg: dict) -> list[dict]:
    prom_url = cfg["prometheus"]["url"]
    timeout = int(cfg["prometheus"].get("timeout_seconds", 10))
    rows = prom_instant(prom_url, "ttf_breach_imminent == 1", timeout)
    breaches = []
    for item in rows:
        m = item.get("metric", {})
        selector = {
            "instance": m.get("instance", "unknown"),
            "resource": m.get("resource", "unknown"),
            "target": m.get("target", "unknown"),
        }
        breaches.append(build_metric_context(cfg, selector))
    return breaches


def _loki_query_range(
    loki_url: str,
    logql: str,
    start_ns: int,
    end_ns: int,
    limit: int,
    timeout: int,
) -> list[tuple[int, str]]:
    resp = requests.get(
        f"{loki_url.rstrip('/')}/loki/api/v1/query_range",
        params={
            "query": logql,
            "start": str(start_ns),
            "end": str(end_ns),
            "limit": str(limit),
            "direction": "backward",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"Loki error: {payload}")
    lines: list[tuple[int, str]] = []
    for stream in payload.get("data", {}).get("result", []):
        for ts_str, line in stream.get("values", []):
            lines.append((int(ts_str), line))
    lines.sort(key=lambda x: x[0])
    return lines


def fetch_loki_logs(cfg: dict, instance: str) -> tuple[str, list[str]]:
    loki_cfg = cfg["loki"]
    loki_url = loki_cfg["url"]
    timeout = int(loki_cfg.get("timeout_seconds", 10))
    lookback_min = int(loki_cfg.get("lookback_minutes", 30))
    limit = int(loki_cfg.get("max_log_lines", 80))

    host_label = loki_cfg["host_label"]
    host_value = loki_cfg.get("instance_map", {}).get(instance, instance.split(":")[0])
    matchers = [f'{host_label}="{host_value}"']
    for k, v in (loki_cfg.get("extra_matchers") or {}).items():
        matchers.append(f'{k}="{v}"')
    selector = "{" + ", ".join(matchers) + "}"

    now = time.time()
    end_ns = int(now * 1e9)
    start_ns = int((now - lookback_min * 60) * 1e9)

    error_regex = loki_cfg.get("error_regex", "").strip()
    logql = f'{selector} |~ "(?i){error_regex}"' if error_regex else selector
    lines = _loki_query_range(loki_url, logql, start_ns, end_ns, limit, timeout)

    # Fall back to recent unfiltered logs if no error keywords matched
    if not lines and error_regex:
        log.info("No keyword-matched logs for %s; falling back to recent unfiltered logs.", selector)
        logql = selector
        lines = _loki_query_range(loki_url, logql, start_ns, end_ns, limit, timeout)

    formatted = []
    for ts_ns, msg in lines:
        ts_iso = dt.datetime.fromtimestamp(ts_ns / 1e9, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        formatted.append(f"[{ts_iso}] {msg.strip()}")
    return logql, formatted


def build_prompt(metric_ctx: dict, logql: str, logs: list[str], extra_note: str | None = None) -> str:
    log_block = "\n".join(logs) if logs else "(No matching log lines returned from Loki in the lookback window.)"
    note_block = f"\nAdditional test context:\n{extra_note}\n" if extra_note else ""
    return (
        f"Analyze the following imminent breach alert.\n\n"
        f"Prometheus TTF Metrics:\n{json.dumps(metric_ctx, indent=2)}\n"
        f"{note_block}\n"
        f"Loki LogQL query used: {logql}\n"
        f"Recent worker logs ({len(logs)} lines):\n{log_block}\n"
    )


def enforce_risk_policy(report: RootCauseReport) -> RootCauseReport:
    # Deterministic safety gate: never auto-heal high-risk or unknown failures
    if report.error_category in HIGH_RISK_CATEGORIES or report.risk_level == "HIGH":
        report.risk_level = "HIGH"
        report.next_step = "EMAIL_APPROVAL_4A"
    else:
        report.risk_level = "LOW"
        report.next_step = "GITOPS_REMEDIATION_4B"
    report.confidence = max(0.0, min(1.0, float(report.confidence)))
    report.evidence_from_logs = report.evidence_from_logs[:5]
    return report


def run_gemini_rca(model_name: str, prompt: str) -> RootCauseReport:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError(
            "No API key found. Add GEMINI_API_KEY to ~/.gemini.env and run: "
            "set -a && source ~/.gemini.env && set +a"
        )
    client = genai.Client()
    try:
        interaction = client.interactions.create(
            model=model_name,
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RootCauseReport.model_json_schema(),
            },
        )
        report = RootCauseReport.model_validate_json(interaction.output_text)
    finally:
        client.close()
    return enforce_risk_policy(report)


def save_report(reports_dir: Path, payload: dict) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = reports_dir / f"rca_{ts_slug}.json"
    latest_file = reports_dir / "latest_rca.json"
    text = json.dumps(payload, indent=2)
    out_file.write_text(text, encoding="utf-8")
    latest_file.write_text(text, encoding="utf-8")
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Module 3: AI Root-Cause Analysis using Loki + Gemini.")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--dry-run", action="store_true", help="Fetch metrics and Loki logs without calling Gemini.")
    parser.add_argument("--simulate", action="store_true", help="Run RCA for a target worker even if ttf_breach_imminent == 0.")
    parser.add_argument("--instance", default="10.0.2.21:9100", help="Worker instance for --simulate.")
    parser.add_argument("--resource", default="disk", help="Resource for --simulate (disk, memory, cpu).")
    parser.add_argument("--target", default="/", help="Target for --simulate (/ or system).")
    parser.add_argument("--synthetic-log", default="", help="Optional simulated error log line appended during --simulate.")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    model_name = cfg["gemini"]["model"]
    reports_dir = Path(__file__).parent / cfg["output"].get("reports_dir", "reports")

    if args.simulate:
        selector = {"instance": args.instance, "resource": args.resource, "target": args.target}
        breaches = [build_metric_context(cfg, selector)]
        log.info("Simulation mode active for %s", selector)
    else:
        breaches = fetch_imminent_breaches(cfg)
        if not breaches:
            log.info("No imminent breaches (ttf_breach_imminent == 1). Nothing to analyze.")
            return 0

    for ctx in breaches:
        logql, logs = fetch_loki_logs(cfg, ctx["instance"])
        if args.simulate and args.synthetic_log:
            now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            logs.append(f"[{now_iso}] {args.synthetic_log}")

        prompt = build_prompt(
            ctx,
            logql,
            logs,
            extra_note="SIMULATION MODE: synthetic breach evaluation." if args.simulate else None,
        )

        if args.dry_run:
            log.info("Dry run complete for %s (fetched %d Loki lines via %s).", ctx["instance"], len(logs), logql)
            print(prompt)
            continue

        log.info("Calling Gemini model '%s' for %s (%s / %s)...", model_name, ctx["instance"], ctx["resource"], ctx["target"])
        report = run_gemini_rca(model_name, prompt)
        output = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "model": model_name,
            "simulated": args.simulate,
            "metrics": ctx,
            "loki_query": logql,
            "log_line_count": len(logs),
            "analysis": report.model_dump(),
        }
        saved_path = save_report(reports_dir, output)
        log.info("Saved RCA report to %s", saved_path)
        print(json.dumps(output, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
