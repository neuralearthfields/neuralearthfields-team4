# Best accuracy

The tiled MODIS neighborhood blend scored **76.5950%** on the organizer’s interpolator evaluation (submission `f18de331-058a-4b65-8fc0-a54666f5256d`). It reached **76.4575%** on the fixed 13 km geographic holdout and **78.4557%** on the separate 2,655-point public test.

The blend assigns 80% weight to the multiscale MODIS neighborhood classifier and 20% to four regional models. The team selected the mixture on geographic selection blocks and evaluated it on separate confirmation blocks. The tiled export matched the original outputs on all 550,383 checked coordinates. The [candidate record](candidate.json) lists the component trials, weights and source revisions. The [organizer result](organizer-score.json) identifies the scored archive.

To retrieve the 959,733,312-byte archive, run this from the repository root with Git LFS installed. Extract both files into the same directory so ONNX Runtime can load the external weights.

```sh
git lfs pull --include="experiments/best_accuracy/submission.zip"
cd experiments/best_accuracy
unzip submission.zip
```

Archive SHA-256: `be0d907f44f4c221412bbd44bb2bd3ce6d510f7601dba999aec0dd7f89c92d56`.
