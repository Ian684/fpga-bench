"""Benchmark runner, numerical accuracy scoring, and Roofline/DMA calibration."""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION

ALIASES = {"pynq-z2": "xc7z020", "arty-a7-35t": "xc7a35t", "arty-a7-100t": "xc7a100t"}


def resolve_target(name: str) -> str:
    k = name.strip().lower()
    return ALIASES.get(k, k)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _score_accuracy(golden: list[float], actual: list[float], max_tol: float) -> dict[str, Any]:
    if not golden or not actual:
        return {"checked": False, "max_abs_err": 0.0, "mse": 0.0, "cosine_sim": 1.0, "pass": True}
    n = min(len(golden), len(actual))
    g = golden[:n]
    a = actual[:n]
    diffs = [abs(x - y) for x, y in zip(g, a)]
    max_err = max(diffs)
    mse = sum(d * d for d in diffs) / n
    dot = sum(x * y for x, y in zip(g, a))
    ng = math.sqrt(sum(x * x for x in g))
    na = math.sqrt(sum(y * y for y in a))
    cos = (dot / (ng * na)) if (ng > 0 and na > 0) else (1.0 if g == a else 0.0)
    return {
        "checked": True,
        "samples": n,
        "max_abs_err": round(max_err, 6),
        "mse": round(mse, 8),
        "cosine_sim": round(cos, 6),
        "tolerance": max_tol,
        "pass": max_err <= max_tol,
    }


def run_benchmark(manifest_path: Path, *, target: str = "xc7z020", allow_exec: bool = False) -> dict[str, Any]:
    if not manifest_path.exists():
        raise ValueError(f"Benchmark manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    canon = resolve_target(str(raw.get("target", target)))
    name = str(raw.get("name", manifest_path.stem))

    # Optional command execution only when user passes --exec
    exec_stdout = ""
    if allow_exec and raw.get("command"):
        proc = subprocess.run(raw["command"], shell=False, capture_output=True, text=True, check=True)
        exec_stdout = proc.stdout.strip()[:200]

    lat_samples = sorted(float(x) for x in raw.get("latency_ms_samples", []))
    if not lat_samples:
        raise ValueError("Manifest must include non-empty 'latency_ms_samples'")

    p50 = _percentile(lat_samples, 50.0)
    p95 = _percentile(lat_samples, 95.0)
    p99 = _percentile(lat_samples, 99.0)
    mean_ms = statistics.mean(lat_samples)
    min_ms = lat_samples[0]
    max_ms = lat_samples[-1]

    ops = float(raw.get("total_ops", 0.0))
    total_bytes = float(raw.get("total_bytes", 0.0))
    cpu_ms = float(raw.get("cpu_baseline_ms", 0.0))
    dma_ms = float(raw.get("dma_ms", 0.0))
    kernel_cycles = int(raw.get("kernel_cycles", 0))
    fmax_mhz = float(raw.get("fmax_mhz", 100.0))
    power_mw = float(raw.get("power_mw", 0.0))

    kernel_ms = (kernel_cycles / (fmax_mhz * 1e6)) * 1000.0 if kernel_cycles > 0 else max(0.0, mean_ms - dma_ms)
    gops = (ops / 1e9) / (mean_ms / 1000.0) if (ops > 0 and mean_ms > 0) else 0.0
    gbps = (total_bytes / 1e9) / (dma_ms / 1000.0) if (total_bytes > 0 and dma_ms > 0) else (
        (total_bytes / 1e9) / (mean_ms / 1000.0) if (total_bytes > 0 and mean_ms > 0) else 0.0
    )
    speedup = (cpu_ms / mean_ms) if (cpu_ms > 0 and mean_ms > 0) else 0.0
    energy_mj = (power_mw * mean_ms) / 1000.0 if power_mw > 0 else 0.0

    acc = _score_accuracy(
        [float(x) for x in raw.get("golden_outputs", [])],
        [float(x) for x in raw.get("actual_outputs", [])],
        float(raw.get("max_abs_err_tol", 1.0)),
    )

    findings: list[dict[str, str]] = []
    if acc["checked"] and not acc["pass"]:
        findings.append({"severity": "ERROR", "code": "BENCH_ACCURACY_FAIL", "message": f"MaxAbsErr {acc['max_abs_err']} > tolerance {acc['tolerance']}.", "location": name})
    if speedup > 0 and speedup < 1.0:
        findings.append({"severity": "WARNING", "code": "BENCH_SLOWER_THAN_CPU", "message": f"Accelerator speedup {speedup:.2f}x < 1.0x vs CPU baseline.", "location": name})

    has_err = any(f["severity"] == "ERROR" for f in findings)
    has_warn = any(f["severity"] == "WARNING" for f in findings)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "fpga-bench",
        "command": "run",
        "status": "fail" if has_err else ("warn" if has_warn else "pass"),
        "target": canon,
        "inputs": {"manifest": manifest_path.as_posix(), "name": name, "sample_count": len(lat_samples), "exec_ran": bool(exec_stdout)},
        "metrics": {
            "mean_ms": round(mean_ms, 4),
            "p50_ms": round(p50, 4),
            "p95_ms": round(p95, 4),
            "p99_ms": round(p99, 4),
            "min_ms": round(min_ms, 4),
            "max_ms": round(max_ms, 4),
            "dma_ms": round(dma_ms, 4),
            "kernel_ms": round(kernel_ms, 4),
            "kernel_cycles": kernel_cycles,
            "throughput_gops": round(gops, 4),
            "effective_gbps": round(gbps, 4),
            "speedup_vs_cpu": round(speedup, 3),
            "energy_mj": round(energy_mj, 4),
            "accuracy": acc,
        },
        "findings": findings,
        "artifacts": [],
    }


def calibrate(
    measured_path: Path,
    *,
    roofline_path: Path | None = None,
    dma_path: Path | None = None,
    target: str = "xc7z020",
) -> dict[str, Any]:
    meas_raw = json.loads(measured_path.read_text(encoding="utf-8"))
    if "metrics" in meas_raw and "mean_ms" in meas_raw["metrics"]:
        meas = meas_raw
    else:
        meas = run_benchmark(measured_path, target=target)
    mm = meas["metrics"]
    canon = resolve_target(str(meas.get("target", target)))
    findings: list[dict[str, str]] = []
    cal: dict[str, Any] = {
        "measured_mean_ms": mm["mean_ms"],
        "measured_gops": mm["throughput_gops"],
        "measured_gbps": mm["effective_gbps"],
        "measured_speedup": mm["speedup_vs_cpu"],
    }

    if roofline_path and roofline_path.exists():
        rl = json.loads(roofline_path.read_text(encoding="utf-8"))
        rlm = rl.get("metrics", {})
        pred_gops = float(rlm.get("attainable_gops", rlm.get("peak_gops", 0.0)))
        pred_spd = float(rlm.get("theoretical_speedup", 0.0))
        if pred_gops > 0 and mm["throughput_gops"] > 0:
            eff = round(mm["throughput_gops"] / pred_gops, 4)
            err_pct = round(((mm["throughput_gops"] - pred_gops) / pred_gops) * 100.0, 2)
            cal["roofline_pred_gops"] = pred_gops
            cal["compute_efficiency"] = eff
            cal["roofline_gops_error_pct"] = err_pct
            if abs(err_pct) > 25.0:
                findings.append({"severity": "WARNING", "code": "CAL_ROOFLINE_DRIFT", "message": f"Measured GOPS differs from Roofline by {err_pct:+.1f}% (efficiency factor={eff}).", "location": roofline_path.name})
        if pred_spd > 0 and mm["speedup_vs_cpu"] > 0:
            cal["roofline_pred_speedup"] = pred_spd
            cal["speedup_error_pct"] = round(((mm["speedup_vs_cpu"] - pred_spd) / pred_spd) * 100.0, 2)

    if dma_path and dma_path.exists():
        dm = json.loads(dma_path.read_text(encoding="utf-8"))
        dmm = dm.get("metrics", {})
        pred_bw = float(dmm.get("dma_only_gbps", dmm.get("effective_gbps", 0.0)))
        pred_lat = float(dmm.get("total_latency_ms", 0.0))
        if pred_bw > 0 and mm["effective_gbps"] > 0:
            derate = round(mm["effective_gbps"] / pred_bw, 4)
            err_pct = round(((mm["effective_gbps"] - pred_bw) / pred_bw) * 100.0, 2)
            cal["dma_pred_gbps"] = pred_bw
            cal["bw_derate"] = derate
            cal["dma_bw_error_pct"] = err_pct
            if abs(err_pct) > 20.0:
                findings.append({"severity": "WARNING", "code": "CAL_DMA_DRIFT", "message": f"Measured BW differs from dma-budget by {err_pct:+.1f}% (bw_derate={derate}).", "location": dma_path.name})
        if pred_lat > 0:
            cal["dma_pred_ms"] = pred_lat
            cal["fixed_overhead_ms"] = round(mm["mean_ms"] - pred_lat, 4)

    has_warn = any(f["severity"] == "WARNING" for f in findings)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "fpga-bench",
        "command": "calibrate",
        "status": "warn" if has_warn else "pass",
        "target": canon,
        "inputs": {
            "measured": measured_path.as_posix(),
            "roofline": roofline_path.as_posix() if roofline_path else None,
            "dma": dma_path.as_posix() if dma_path else None,
        },
        "metrics": cal,
        "findings": findings,
        "artifacts": [],
    }


def compare_benches(base_path: Path, cand_path: Path, *, max_latency_increase_pct: float = 5.0) -> dict[str, Any]:
    def _load_metrics(p: Path) -> dict[str, Any]:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if "metrics" in raw and "mean_ms" in raw["metrics"]:
            return raw["metrics"]
        return run_benchmark(p)["metrics"]

    bm = _load_metrics(base_path)
    cm = _load_metrics(cand_path)
    b_ms = float(bm["mean_ms"])
    c_ms = float(cm["mean_ms"])
    pct = round(((c_ms - b_ms) / b_ms) * 100.0, 2) if b_ms > 0 else 0.0
    regressed = pct > max_latency_increase_pct
    findings = []
    if regressed:
        findings.append({"severity": "ERROR", "code": "BENCH_LATENCY_REGRESSION", "message": f"Mean latency regressed {b_ms} ms -> {c_ms} ms (+{pct}% > {max_latency_increase_pct}%).", "location": cand_path.name})
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "fpga-bench",
        "command": "compare",
        "status": "fail" if regressed else "pass",
        "target": "bench",
        "inputs": {"baseline": base_path.as_posix(), "candidate": cand_path.as_posix(), "max_latency_increase_pct": max_latency_increase_pct},
        "metrics": {"baseline_ms": b_ms, "candidate_ms": c_ms, "delta_pct": pct, "regressed": regressed},
        "findings": findings,
        "artifacts": [],
    }
