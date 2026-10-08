# Biological Learning Benchmarks

How do alternative credit-assignment rules differ from backpropagation in task performance, learning cost, learned representations, and retention of earlier tasks? Biological Learning Benchmarks provides a small, configurable PyTorch benchmark for **backpropagation**, **Forward-Forward**, and **predictive coding** on MNIST. It supports matched LeNet-style networks, explicit data budgets, saved activations, and a simple sequential digit-class experiment.

The benchmark is intended for research exploration and teaching. Classification accuracy alone cannot establish biological plausibility, interpretability, or disentanglement.

## Methods and experimental design

| Rule | Training signal | Prediction | Main settings |
| --- | --- | --- | --- |
| Backpropagation (BP) | Global squared error to one-hot labels; optional cross-entropy | One feedforward pass | Optimizer, learning rate, supervised loss |
| Forward-Forward (FF) | Local softplus losses favoring high goodness for correct-label inputs and low goodness for wrong-label inputs | Score all ten label hypotheses by summed stage goodness | Goodness threshold, learning rate |
| Predictive coding (PC) | Relax hidden beliefs to reduce squared prediction error, then update weights locally | One feedforward pass | Inference step size, number of inference iterations |

The default comparison uses the same image preprocessing, stratified train/validation split, test examples, hidden dimensions, pooling, and outer training budget. BP and PC start from identical parameters for the same seed. FF appends class information to its input and normalizes between stages, so its graph, first-layer parameter count, training objective, and prediction cost differ. This is a comparison of specified implementations of learning rules rather than a universal ranking.

See [methodology](docs/methodology.md) for equations, stage boundaries, normalization, and timing conventions.

## Installation

Use Python 3.11 or later with a compatible PyTorch/torchvision pair. A CPU installation is sufficient for the examples:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

For GPU use, select a compatible installation from [PyTorch](https://pytorch.org/get-started/locally/) and set `device: cuda`. Strict deterministic execution can reject GPU operations without deterministic implementations. `device: auto` selects CUDA when available and CPU otherwise.

## Quick start

Run all three rules on an offline synthetic pattern task to check the installation:

```bash
python -m biolearn.sweep --config configs/smoke.yaml
python -m biolearn.compare runs/smoke --output reports/smoke
```

Run a short MNIST comparison with 3,000 training examples, 1,000 validation examples, 2,000 test examples, and three epochs:

```bash
python -m biolearn.sweep --config configs/mnist_quick.yaml --download
python -m biolearn.compare runs/quick --output reports/quick
```

Dataset downloads require `--download` or `data.download: true`. Subsequent runs reuse the local dataset. The three longer configurations are:

```bash
python -m biolearn.run --config configs/mnist_backprop.yaml --download
python -m biolearn.run --config configs/mnist_forward_forward.yaml
python -m biolearn.run --config configs/mnist_predictive_coding.yaml
python -m biolearn.compare runs/mnist --output reports/mnist
```

Each invocation creates a unique run directory and prints its path. Training runs never overwrite previous runs. Report commands write to the chosen report directory, replacing report files there. All configured paths resolve relative to the working directory. Run the commands from the repository root.

## Inputs, configuration, and outputs

Supported datasets are MNIST, FashionMNIST, and the offline synthetic pattern task. Images are grayscale and resized to 32 × 32. There are ten classes. FashionMNIST is an additional compatible dataset option; no FashionMNIST results are reported here. Its default preprocessing deliberately uses the same fixed normalization as MNIST, which may warrant tuning for a dedicated study.

The supported architectures are `lenet` and `mlp`. LeNet uses convolutional widths 6, 16, and 120, then a configurable hidden width (default 84) and a ten-unit final stage. An MLP uses configurable `hidden_dims`. This package does not provide arbitrary architecture adapters.

Configuration keys and defaults appear in [configuration and run format](docs/experiments.md). Misspelled keys and unsupported settings produce errors. Use `--rule`, `--seed`, or `--output-dir` to override those values for a single run.

Each completed run contains:

```text
run.json                # resolved settings, history, metrics, timing, work counts, environment
config.yaml             # complete configuration with defaults filled in
splits.json             # training, validation, and test source indices and preprocessing
checkpoint.pt           # model parameters and optimizer states
representations.npz     # aligned test sample IDs, labels, and named stage activations
```

Accuracy, macro precision/recall/F1, and confusion matrices use a common evaluation procedure. FF evaluation loss is `null`, since goodness scores are not supervised logits. Training objectives are rule-specific and should not be plotted as a common loss. Training time excludes evaluation and representation extraction. FF's ten-hypothesis prediction time is saved separately. Counts of original example presentations, optimizer steps, and PC inference iterations help describe the computation actually performed.

`biolearn.compare` reads saved runs, checks matching evaluation samples and experimental settings, and produces CSV/JSON tables and a figure. Multiple distinct seeds produce a mean and sample standard deviation; a single seed produces no uncertainty estimate. Different training budgets are kept as separate groups. Duplicate rule/seed/budget records are rejected to avoid treating repeated runs as independent seeds.

## Training and sample efficiency

Accuracy against example presentations or measured time describes learning progress under repeated exposure. To study **unique-data sample efficiency**, explicitly vary the number of available training examples:

```bash
python -m biolearn.sweep --config configs/mnist_quick.yaml --download \
  --train-limits 500 1500 3000 --seeds 11 22 33 --output-dir runs/budgets
python -m biolearn.compare runs/budgets --output reports/budgets
```

Smaller balanced subsets are prefixes of larger subsets under a fixed split seed. Validation/test examples stay fixed across data budgets and training seeds. Repeat across split seeds in separate comparison reports to assess sensitivity to data selection. These commands specify an experiment; they do not imply that its results have already been obtained.

## Representation analysis

Saved activations have consistent stage names (`conv1`, `conv2`, `conv3`, `hidden`, `output` for LeNet). All models use the same test examples and order. The analysis supports correlation RDMs, mean squared Euclidean RDMs, PCA, t-SNE, metric MDS, and optional UMAP. It also plots paths of layer RDMs using MDS of angular distances between their vectorized dissimilarities.

```bash
python -m biolearn.representations runs/quick/<bp-run> runs/quick/<ff-run> runs/quick/<pc-run> \
  --layer hidden --embedding pca --output reports/representations
# Optional UMAP:
python -m pip install -e ".[umap]"
```

Replace the bracketed run names with the printed run directory names. For an MLP, select `hidden1`, `hidden2`, etc. Three notebooks in `notebooks/` provide examples using saved outputs.

FF representation extraction defaults to `ff_conditioning: neutral`: all label channels are zero. This avoids supplying the true class to the representation analysis, but the neutral input is outside the training label-conditioning protocol. `predicted` uses the model's own selected class, while `true_label` is a label-conditioned diagnostic. These choices answer different questions and are recorded in the run. BP/PC representations are ordinary feedforward activations, not relaxed PC beliefs. Constant activation vectors have undefined correlation distances and remain explicitly undefined rather than being assigned artificial similarities.

RDM and embedding differences are descriptive. Axis directions in independently fitted embeddings cannot be compared directly, and visible clusters do not demonstrate disentanglement.

## Sequential learning

The default sequence is **(0,1), (2,3), (4,5), (6,7), (8,9)**. Each stage sees only the current task's training classes, without replay. Model weights persist across stages. Optimizer state persists by default and can be reset explicitly. Predictions always range over all ten classes, without task identity or class masking. Every epoch evaluates each task, including future tasks, for diagnosis.

```bash
python -m biolearn.sweep --config configs/mnist_sequential_quick.yaml --download
python -m biolearn.compare runs/sequential_quick --output reports/sequential_quick
# Longer experiment: configs/mnist_sequential.yaml
```

The saved matrix has post-task training stages in rows and evaluation tasks in columns. For earlier tasks, the primary forgetting statistic is accuracy immediately after that task was trained minus accuracy after the final task. A second statistic measures the largest observed post-task accuracy minus the final accuracy. The final task is excluded from averages of forgetting. Fractions in JSON become percentage points when multiplied by 100.

This is a simple sequential class-learning protocol. It is not a comprehensive continual-learning benchmark and does not include replay, interleaved training, or regularization methods.

## Executed examples and limitations

[Executed examples](examples/README.md) contain small MNIST comparisons with their machine-readable records. They test the workflow under limited budgets and do not establish a reliable performance ordering. Full-data, multiple-seed studies are needed for stronger conclusions. Runtime comparisons are specific to the recorded hardware, software, thread count, batching, and implementation.

PC uses a finite inference budget and can diverge for large inference step sizes. The code reports failures and never substitutes another learning rule. FF's constant label planes can encourage shortcuts, and its stage normalization and mean-square goodness are substantive implementation choices. Compare their effects explicitly before generalizing beyond these models.

The examples use one simple dataset. Generalization to richer visual tasks, different architectures, realistic online learning, or biological neural circuits remains untested.

## Repository structure and tests

```text
src/biolearn/    configurations, data, networks, learning rules, runners, analyses
configs/        full, quick, synthetic, and sequential experiment settings
notebooks/      analysis examples that read saved runs
docs/           methodology, run format, and collaborative project presentation
examples/       compact records and figures from executed MNIST runs
tests/          data splits, training, locality, checkpoints, metrics, and report checks
```

```bash
python -m pytest -q
ruff check .
```

Tests check software behavior, including the PC energy-gradient relation on a small linear network. They do not validate biological claims or scientific superiority.

## Project context

This benchmark grew out of a collaborative Neuromatch Academy NeuroAI Microlearning project comparing backpropagation, Forward-Forward, and predictive coding. It provides a personal implementation for reproducing and extending that scientific comparison. The [collaborative repository](https://github.com/jesuinovieira/backpropaganda), [project presentation](docs/course_project_presentation.pptx), and [Neuromatch materials](https://instructor.neuroai.neuromatch.io/projects/project-notebooks/Microlearning.html) are acknowledged here.

The collaborative presentation reports MNIST test accuracies of 99.2% (BP), 95.4% (FF), and 96.5% (PC), differing representation geometries, and forgetting under a simplified online-learning experiment. Those are reported course-project findings, not measurements from the current implementation. Its efficiency figure reports 9.42, 34.63, and 32.36 seconds per epoch respectively; these timings are specific to that experiment. It does not establish superior interpretability or disentanglement. Its stated limitations include the single simple task, architecture dependence, and simplified sequential protocol.

## References

- Rumelhart, Hinton & Williams (1986), [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0).
- Hinton (2022), [The Forward-Forward Algorithm: Some Preliminary Investigations](https://arxiv.org/abs/2212.13345).
- Whittington & Bogacz (2017), [An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity](https://doi.org/10.1162/NECO_a_00949).
- Rosenbaum (2022), [On the relationship between predictive coding and backpropagation](https://doi.org/10.1371/journal.pone.0266102), and the [2025 correction](https://doi.org/10.1371/journal.pone.0320944). [Torch2PC](https://github.com/RobertRosenbaum/Torch2PC) provides a related implementation of these methods.
- LeCun et al. (1998), [Gradient-based learning applied to document recognition](https://doi.org/10.1109/5.726791), and [torchvision MNIST documentation](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).
- [PyTorch](https://pytorch.org/), [torchvision](https://docs.pytorch.org/vision/stable/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), and [Matplotlib](https://matplotlib.org/) provide the numerical, data, and visualization infrastructure.
