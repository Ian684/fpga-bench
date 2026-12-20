"""Unit tests for fpga-bench."""

from __future__ import annotations

import unittest
from pathlib import Path

from fpga_bench.bench import calibrate, compare_benches, run_benchmark
from fpga_bench.cli import main

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class TestFpgaBench(unittest.TestCase):
    def test_run_benchmark_metrics_and_accuracy(self) -> None:
        res = run_benchmark(EXAMPLES / "dot4_cnn_bench.json", target="pynq-z2")
        self.assertEqual(res["target"], "xc7z020")
        self.assertEqual(res["status"], "pass")
        self.assertGreater(res["metrics"]["speedup_vs_cpu"], 5.0)
        self.assertTrue(res["metrics"]["accuracy"]["pass"])
        self.assertGreater(res["metrics"]["accuracy"]["cosine_sim"], 0.999)

    def test_calibrate_against_roofline_and_dma(self) -> None:
        res = calibrate(
            EXAMPLES / "dot4_cnn_bench.json",
            roofline_path=EXAMPLES / "sample_roofline.json",
            dma_path=EXAMPLES / "sample_dma.json",
        )
        self.assertIn("compute_efficiency", res["metrics"])
        self.assertIn("bw_derate", res["metrics"])
        self.assertIn("fixed_overhead_ms", res["metrics"])

    def test_compare_regression_exit_2(self) -> None:
        # candidate slower than baseline -> exit 2
        cmp_res = compare_benches(EXAMPLES / "dot4_cnn_bench.json", EXAMPLES / "baseline_bench.json", max_latency_increase_pct=5.0)
        self.assertTrue(cmp_res["metrics"]["regressed"])
        self.assertEqual(main(["compare", str(EXAMPLES / "dot4_cnn_bench.json"), str(EXAMPLES / "baseline_bench.json"), "--strict"]), 2)


if __name__ == "__main__":
    unittest.main()
