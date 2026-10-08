# Configuration and run format

YAML files can omit fields to use the defaults below. Unknown fields are rejected. Boolean values must be YAML booleans, not quoted strings.

| Section | Defaults and meaning |
| --- | --- |
| Top level | `rule: backprop`, `seed: 42`, `device: cpu`, `deterministic: true`, `num_threads: 2`, `output_dir: runs` |
| `data` | `name: mnist`, `root: data`, `download: false`, `split_seed: 123`, `validation_fraction: 0.1` |
| Data budgets | `train_limit`, `validation_limit`, `test_limit`: `null` for all available examples, otherwise integers ≥10 |
| Synthetic data | `synthetic_train_size: 400`, `synthetic_test_size: 200`; templates are shared across partitions with independent noise |
| `model` | `architecture: lenet`, `latent_dim: 84`, `pooling: average`; MLP uses `hidden_dims: [128, 64]` |
| `training` | `epochs: 25`, `batch_size: 32`, `learning_rate: 0.001`, `optimizer: adam`, `supervised_loss: mse` |
| FF | `ff_threshold: 2.0`; mean-square stage goodness and RMS normalization are fixed conventions |
| PC | `pc_inference_steps: 20`, `pc_inference_lr: 0.1`; squared-error energy with simultaneous state updates |
| `representations` | `samples_per_class: 20`, `ff_conditioning: neutral`; set samples to `0` to disable extraction |
| `sequential` | `enabled: false`, `tasks: [[0,1],[2,3],[4,5],[6,7],[8,9]]`, `epochs_per_task: 10`, `reset_optimizer: false` |

Set a representation budget that fits every test class. In a run with `test_limit: 100`, at most ten examples per class are available. A representation-budget error marks the run failed, so choose compatible limits before launching a long experiment.

## Extending experiments

For FashionMNIST, change `data.name` to `fashion_mnist` and use a separate output directory. For an MLP, change `model.architecture` to `mlp` and select appropriate hidden sizes. BP-only cross-entropy is available by changing `supervised_loss` to `cross_entropy`. PC requires `mse`. Additional dataset or architecture support requires changing the data loader or stage builder and documenting its assumptions.

For a new learning rule, add its update procedure in `rules.py`, specify the prediction and representation path in `models.py`, extend configuration validation, and add a small training/checkpoint test. Do not infer locality from an algorithm name: verify where gradients can travel.

## Run schema

`run.json` uses `schema_version: 1`. Key fields are:

- `status`: `running`, `complete`, or `failed`. Failed runs preserve completed history and the error description. Comparison commands accept only complete runs.
- `config`: all settings, including defaults. The requested device remains here; the actual device appears in `environment`.
- `environment`: Python, package versions, platform/processor, actual device, thread count, CUDA version, and Git commit when available.
- `data_sizes`, `split_index_sha256`: actual partition sizes and a digest of saved partition indices. `splits.json` supplies the indices and preprocessing.
- `history`: epoch/stage identifiers, sample-weighted training objective, local objectives, examples seen, training time, validation metrics/time, and per-task metrics/time for sequential runs.
- `test`, `test_seconds`: final held-out metrics and prediction wall time. FF loss is `null`.
- `work`: training batches, optimizer steps, PC inference iterations, and FF positive/negative view counts.
- `representations`: archive path, sample count, named layers, FF conditioning, and activation convention, or `null` when disabled.
- `sequential`: task groups, post-task accuracy matrix, retention statistics, and prediction space, or `null` for standard runs.
- `checkpoint`: path to final model/optimizer state. Loading supports evaluation; automatic mid-run continuation is not provided.

The `.npz` representation archive contains numeric arrays only. `labels` and `sample_ids` identify the aligned test rows. Remaining keys name activation arrays shaped `(samples, features)`. Load with `numpy.load(path, allow_pickle=False)`.

```python
from biolearn.artifacts import load_checkpoint
from biolearn.data import load_data, make_loader
from biolearn.evaluation import evaluate
import torch

model, config = load_checkpoint("runs/mnist/<run>/checkpoint.pt")
data = load_data(config.data)
metrics = evaluate(model, make_loader(data.test, 64), torch.device("cpu"),
                   config.training.supervised_loss)
print(metrics["accuracy"])
```

## Comparing runs

Comparison checks the dataset, validation/test indices, preprocessing, model settings, sequential protocol, supervised-loss convention, outer training schedule, and recorded runtime environment. Different training limits and training seeds are supported. Different split seeds, architectures, losses, hyperparameters, or machines belong in separate controlled comparisons.

Keep reports separate when changing FF thresholds or PC inference settings. These settings are algorithm-specific, so a sweep with multiple such settings should explicitly label the study and use distinct output roots. Reports contain the full per-run records rather than interpreting different objectives as a common loss.

Report commands replace files within their explicit `--output` directory. Existing run directories and their checkpoints remain intact.
