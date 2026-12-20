"""CLI for fpga-bench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .bench import calibrate, compare_benches, run_benchmark

VALID_FORMATS = ("text", "json", "md")


def _render(payload: dict[str, Any], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(payload, indent=2)
    cmd = payload["command"]
    m = payload["metrics"]
    if cmd == "compare":
        if fmt == "md":
            return f"# fpga-bench compare — `{payload['status'].upper()}`\n\n- {m['baseline_ms']} ms → {m['candidate_ms']} ms (**{m['delta_pct']:+.2f}%**)\n"
        return f"fpga-bench compare [{payload['status'].upper()}]: {m['baseline_ms']} ms -> {m['candidate_ms']} ms ({m['delta_pct']:+.2f}%)"
    if cmd == "calibrate":
        if fmt == "md":
            lines = [f"# fpga-bench calibrate ({payload['target']}) — `{payload['status'].upper()}`", ""]
            for k, v in m.items():
                lines.append(f"- **{k}:** `{v}`")
            return "\n".join(lines)
        lines = [f"fpga-bench calibrate [{payload['target']}] - Status: {payload['status'].upper()}"]
        for k, v in m.items():
            lines.append(f"  {k:<26} = {v}")
        for f in payload.get("findings", []):
            lines.append(f"  [{f['severity']}] {f['code']}: {f['message']}")
        return "\n".join(lines)

    acc = m["accuracy"]
    if fmt == "md":
        return (
            f"# fpga-bench run ({payload['target']}) — `{payload['status'].upper()}`\n\n"
            f"- **Latency (ms):** mean {m['mean_ms']} · p50 {m['p50_ms']} · p95 {m['p95_ms']} · p99 {m['p99_ms']}\n"
            f"- **Throughput:** {m['throughput_gops']} GOPS · {m['effective_gbps']} GB/s · **{m['speedup_vs_cpu']}×** vs CPU\n"
            f"- **Accuracy:** MaxErr `{acc['max_abs_err']}` · Cosine `{acc['cosine_sim']}` · pass=`{acc['pass']}`\n"
        )
    lines = [
        f"fpga-bench [{payload['target']}] - Status: {payload['status'].upper()} | Speedup: {m['speedup_vs_cpu']:.2f}x",
        f"  Latency: mean={m['mean_ms']:.4f} ms  p50={m['p50_ms']:.4f}  p95={m['p95_ms']:.4f}  p99={m['p99_ms']:.4f}",
        f"  Split:   DMA={m['dma_ms']:.4f} ms  Kernel={m['kernel_ms']:.4f} ms  Energy={m['energy_mj']:.4f} mJ",
        f"  Rate:    {m['throughput_gops']:.3f} GOPS  {m['effective_gbps']:.3f} GB/s",
        f"  Acc:     MaxAbsErr={acc['max_abs_err']}  MSE={acc['mse']}  Cosine={acc['cosine_sim']}  pass={acc['pass']}",
    ]
    for f in payload.get("findings", []):
        lines.append(f"  [{f['severity']}] {f['code']}: {f['message']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fpga-bench", description="FPGA benchmark runner and Roofline/DMA calibrator.")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("run", help="Run benchmark manifest (safe offline trace replay by default)")
    pr.add_argument("manifest", type=Path)
    pr.add_argument("--target", default="xc7z020")
    pr.add_argument("--exec", dest="allow_exec", action="store_true", help="Opt-in to execute manifest command")
    pr.add_argument("--out", type=Path, default=None)
    pr.add_argument("--format", dest="fmt", choices=VALID_FORMATS, default="text")
    pr.add_argument("--strict", action="store_true")

    pcal = sub.add_parser("calibrate", help="Calibrate Roofline/DMA models against measured run")
    pcal.add_argument("measured", type=Path)
    pcal.add_argument("--roofline", type=Path, default=None)
    pcal.add_argument("--dma", type=Path, default=None)
    pcal.add_argument("--target", default="xc7z020")
    pcal.add_argument("--format", dest="fmt", choices=VALID_FORMATS, default="text")
    pcal.add_argument("--strict", action="store_true")

    pc = sub.add_parser("compare", help="Compare baseline vs candidate benchmark runs")
    pc.add_argument("baseline", type=Path)
    pc.add_argument("candidate", type=Path)
    pc.add_argument("--max-latency-increase-pct", type=float, default=5.0)
    pc.add_argument("--format", dest="fmt", choices=VALID_FORMATS, default="text")
    pc.add_argument("--strict", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            res = run_benchmark(args.manifest, target=args.target, allow_exec=args.allow_exec)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(_render(res, args.fmt))
            return 1 if (args.strict and res["status"] == "fail") else 0
        if args.command == "calibrate":
            res = calibrate(args.measured, roofline_path=args.roofline, dma_path=args.dma, target=args.target)
            print(_render(res, args.fmt))
            return 1 if (args.strict and res["status"] == "fail") else 0
        if args.command == "compare":
            res = compare_benches(args.baseline, args.candidate, max_latency_increase_pct=args.max_latency_increase_pct)
            print(_render(res, args.fmt))
            return 2 if (args.strict and res["metrics"]["regressed"]) else 0
    except (ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
