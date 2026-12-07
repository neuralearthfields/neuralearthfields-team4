<h1 align="center">Neural Earth Fields</h1>
<p align="center">Learning continuous representations of our planet.</p>
<p align="center"><a href="https://neuralearthfields.github.io/">Benchmark &amp; Hackathon</a> · Starter notebook</p>

Train a model that maps longitude/latitude to one of 11 [ESA WorldCover](https://esa-worldcover.org) land-cover classes. Two scores:

- **Most Efficient Overfitter.** Memorize all 5,504,940 training points over land with a small submission. The competition scores the uploaded size in decimal MB plus the square of the number of training mistakes. Lower is better, and exact fits rank first. [Competition evaluator](https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition/blob/main/evaluator.py)
- **Overparameterized Interpolator:** accuracy at held-out locations, with no penalty on model size; higher is better. The starter notebook estimates it on a small set of random test points; the final evaluation runs separately on a larger set of held-out points.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neuralearthfields/neuralearthfields-starter/blob/main/starter.ipynb)

## Get started

```sh
uv sync
uv run jupyter lab starter.ipynb
```

[starter.ipynb](starter.ipynb) downloads the data (34 MB, once), trains a degree-24 spherical harmonics encoder with an MLP by default, exports it to `outputs/model.onnx`, packs `outputs/submission.zip` and computes both local scores. Set `encoder = "wrap"` in `Config` to run the Wrap + MLP baseline. For very large models, set `external_weights = True` to pack the weights as `model.onnx.data` inside the ZIP. Trained models are cached in `checkpoints/`. Set `retrain = True` to train again.

## Run experiments

Each trial has a Python file in `experiments/`. Copy [wrap_mlp.py](experiments/wrap_mlp.py) to a new file, change `build_model()` and `TRIAL`, and pass the new filename without `.py`. The model takes float32 longitude/latitude pairs in degrees and returns 11 logits. `Trial` lets you set the training steps, learning rate, batch size, seed, optimizer, loss, and evaluation frequency.

```sh
uv sync
uv run python -m experiments --list
uv run python -m experiments wrap_mlp
```

The runner uses CUDA by default. To request one GPU from Slurm, run this from the repository root on the login node.

```sh
sbatch experiments/run.sbatch wrap_mlp
```

The job prints the report path to `slurm-<job-id>.out`. Pass `--steps 10` for a short training run or `--nearest-neighbour` to also compute the 1-nearest-neighbour reference. The runner reads the notebook's WorldCover files in `data/` and downloads them if missing. Use `--data` to point to a shared copy.

Training and validation gather whole batches from tensors. On CUDA, the runner stages both datasets once and shuffles training rows on the GPU. The tensors use about 84 MiB of GPU memory and the shuffle uses another 42 MiB. Pass `--no-data-on-gpu` or set `data_on_gpu=False` in a trial to gather batches from CPU memory while training on CUDA. Use `--device cpu` to train on CPU.

Open `outputs/experiments/<trial>/<run-id>/report.html` after a run. It shows loss and accuracy curves, training time and steps per second, WorldCover prediction maps, and both local scores. The same directory contains `scores.json`, `metrics.csv`, `config.json`, the checkpoint, the ONNX submission ZIP, and `predictions.npz`. The `train` and `heldout` arrays contain WorldCover class codes in source parquet row order.

The local overfitter score estimates the competition formula using the ZIP size in decimal MB plus squared training mistakes. The report also includes the notebook's stored-value score, which uses the ONNX value count in place of size. Both use local PyTorch predictions. The local interpolator accuracy uses the starter held-out parquet. [Competition evaluator](https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition/blob/main/evaluator.py)

### Results so far

These runs used the starter split of 2,655 held-out points. The runner rows use the final evaluation in `scores.json`. The notebook rows use the last validation entry in the training logs.

| Trial | Run | Steps | Held-out accuracy | Training mistakes | Submission size |
|---|---|---:|---:|---:|---:|
| `wrap_mlp` | Runner | 500 | 60.64% | 2,159,862 | 4.021 MB |
| `sh_mlp_degree_12` | Notebook | 5,000 | 67.50% | — | — |
| `sh_mlp_degree_24` | Notebook | 20,000 | 70.06% | — | — |
| `multiscale_sh_mlp_degree_12` | Notebook | 20,000 | 72.88% | — | — |
| `multiscale_sh_mlp_degree_12` | Runner, GPU batches | 300 | 67.76% | 1,803,303 | 5.816 MB |
| `multiscale_sh_mlp_degree_12` | Runner, CPU batches | 300 | 67.46% | 1,801,402 | 5.816 MB |

The 1-nearest-neighbour reference scored 69.00%. The `compact_hash` run reached 69.27% held-out accuracy at its 105,000-step validation checkpoint. Its final evaluation is pending.

## Submission format

One ONNX file with input `coords` (float32 `[batch, 2]`, longitude/latitude in degrees) and output `logits` (`[batch, 11]`, WorldCover classes in code order).

## Submitting

The notebook's last section uploads `outputs/submission.zip` to the [competition](https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition) and waits for its scores, so you don't have to download the ZIP and use the web page. It needs a Hugging Face account registered for the hackathon and a token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) ("Read" is enough): in Colab save it as the secret `HF_TOKEN`; locally run `hf auth login` once, or paste it when the notebook asks. Give each submission a new name and log it against the commit that produced it.

Data: ESA WorldCover 10 m 2021 v200, © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
