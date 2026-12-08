# Best efficiency

Marvin pool trial `46802eedb9c3` scored **3,707,908** on the full 5 km WorldCover grid. The pool computes `S = E² + P`. The joint-pruned hash-grid model made **zero errors** on both CPU and CUDA and stores **3,707,908 ONNX values**. Its exact-fit ZIP is **2,394,893 bytes** (2.394893 MB).

The run used seed 73 and two trimming passes over the joint-pruned model. The [configuration](config.json) records the source checkpoints, revisions and pruning settings. The [pool scores](scores.json) include verification by execution provider.

Extract [submission.zip](submission.zip) to obtain the standalone `model.onnx`. Archive SHA-256: `73c26a55a5e392add8d52943f3f07f5a3a63b340b20bca0f503f2096551c5241`.
