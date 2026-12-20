<!-- banner:start -->
<p align="center"><img src="docs/images/banner.png" alt="fpga-bench" width="100%"></p>
<!-- banner:end -->

# fpga-bench

`fpga-bench` is a zero-dependency Python CLI for running reproducible FPGA acceleration benchmarks (offline trace replay or opt-in `--exec`), scoring numerical accuracy, and calibrating `accel-roofline` / `dma-budget` analytical models against real measured runs.

### Quick start

```sh
git clone https://github.com/Ian684/fpga-bench.git
cd fpga-bench

python -m fpga_bench run examples/dot4_cnn_bench.json --target pynq-z2
python -m fpga_bench calibrate examples/dot4_cnn_bench.json --roofline examples/sample_roofline.json --dma examples/sample_dma.json
python -m fpga_bench compare examples/baseline_bench.json examples/dot4_cnn_bench.json --max-latency-increase-pct 5 --strict
```

## Development

Requires Python 3.10+; zero external dependencies.

```sh
python -m unittest discover -s tests -v
python -m compileall -q fpga_bench tests
```

## License

Copyright © 2026 Ian684. Licensed under the MIT License; see [LICENSE](LICENSE).
