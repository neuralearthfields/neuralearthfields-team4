# Best efficiency

Marvin pool trial `46802eedb9c3` scored **3,707,908** on the full 5 km WorldCover grid. The pool computes `S = E² + P`. The joint-pruned hash-grid model made **zero errors** on both CPU and CUDA and stores **3,707,908 ONNX values**. Its exact-fit ZIP is **2,394,893 bytes** (2.394893 MB).

The run used seed 73 and two trimming passes over the joint-pruned model. The [configuration](config.json) records the source checkpoints, revisions and pruning settings. The [pool scores](scores.json) include verification by execution provider.

Extract [submission.zip](submission.zip) to obtain the standalone `model.onnx`. Archive SHA-256: `73c26a55a5e392add8d52943f3f07f5a3a63b340b20bca0f503f2096551c5241`.

## Train and score

Run the [standalone experiment](../best_efficiency.py) from the repository root on a CUDA machine with Python 3.12, `uv` and `pigz`. It trains the INT4 base and the floating residual from WorldCover, prunes and packs their learned tables, exports the ONNX graph and scores the ZIP on the full grid with CPU and CUDA.

```sh
uv run experiments/best_efficiency.py --data data --output outputs/best_efficiency
```

The base fit uses an eight-minute floating-point phase within a 15-minute budget. Hardware speed changes the number of updates and can change the final score. To reproduce the pruning stage from the original fitted weights on Marvin, pass the `source` and `resume_residual` directories from [config.json](config.json) as `--base` and `--residual`. The output includes `submission.zip`, `model.onnx`, the run configuration and per-provider verification.
