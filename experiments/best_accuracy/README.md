# Learned accuracy model

Trial `d0e0c7910a77` learned from WorldCover training labels and coordinates alone. Eight spatial resolutions each start with 32,749 randomly initialized vectors of length two. Nearby coordinates share and interpolate those vectors. A two-layer classifier combines them with periodic coordinate features and predicts one of eleven classes. Backpropagation fits both the vectors and classifier.

The archived export scored **71.05%** on the fixed 13 km geographic holdout (391,023 of 550,378 correct) and **72.81%** on the public test (1,933 of 2,655). The ZIP contains a single 2.37 MB ONNX model. The candidate record includes its SHA-256, initializer shapes and independent CPU scores.

```sh
uv run experiments/best_accuracy.py --data data --output outputs/best_accuracy
```

The [table-free baseline](../simple_accuracy.py) uses a global Fourier MLP. The [historical imagery blend](../simplification/historical_imagery_blend/candidate.json) stored a satellite mosaic. Its organizer score applies only to that archived submission.
