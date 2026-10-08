# Executed MNIST examples

These examples are measurements from the included implementation. They use deliberately small budgets to exercise the complete workflow. They are not the quantitative results reported in the collaborative course-project presentation.

## Classification

The [classification report](mnist_quick/README.md) uses a matched LeNet-style network, 3,000 training examples, 1,000 validation examples, 2,000 held-out test examples, three epochs, and training seeds **7, 19, 42**. The split seed is 123. PC uses five inference steps with step size 0.1. All runs use CPU execution with two PyTorch threads and the same recorded package versions.

| Rule | Test accuracy, mean ± sample SD | Mean training wall time |
| --- | ---: | ---: |
| BP | 82.53 ± 0.68% | 3.71 s |
| FF | 47.72 ± 8.42% | 7.50 s |
| PC | 81.92 ± 0.67% | 9.57 s |

The short FF runs are still improving and show substantial variation across seeds. These measurements do not establish what each rule can achieve with suitable training budgets and hyperparameters. The time measurements exclude evaluation and representation extraction; they are specific to this environment.

![Classification comparison](mnist_quick/comparison.png)

## Representations

The [representation outputs](mnist_representations/representations.json) compare the seed-42 models on 100 identical test examples, ten from each class. They include hidden-stage PCA, correlation RDMs, and [layer RDM geometry](mnist_representations/geometry_path.png). FF uses neutral label channels. These are descriptive differences; they do not demonstrate superior interpretability or disentanglement.

![Representations](mnist_representations/representations.png)

## Sequential learning

The sequential example uses 3,000 total available training examples, balanced across ten digits; each stage sees approximately 600 current-task examples. It evaluates 1,000 held-out examples and uses two epochs per digit pair with seed 42. The task order is (0,1), (2,3), (4,5), (6,7), (8,9). Optimizer state persists, there is no replay, and every prediction can select any of the ten classes.

BP and PC learn their current digit pairs but lose substantial accuracy on earlier pairs. Their mean signed post-training drops are 90.75 and 89.88 percentage points respectively. FF's own-task endpoint accuracies are poor at this budget, so its smaller average drop is not evidence of better retention. Inspect the [post-task matrices](mnist_sequential/sequential.png) and individual histories to distinguish failure to learn from forgetting.

![Sequential accuracy matrices](mnist_sequential/sequential.png)

## Audit and reproduce

The `runs/` subdirectories in the classification and sequential report folders contain resolved configurations, split indices, histories, final checkpoints, and activation archives. [artifact_manifest.json](artifact_manifest.json) lists SHA-256 hashes for these records and generated figures. Dataset download files are not distributed with the examples.

To regenerate a comparison from the packaged records:

```bash
python -m biolearn.compare examples/mnist_quick/runs --output reports/packaged_comparison
python -m biolearn.compare examples/mnist_sequential/runs --output reports/packaged_sequential
```

To rerun training:

```bash
python -m biolearn.sweep --config configs/mnist_quick.yaml --seeds 7 19 42 --download
python -m biolearn.sweep --config configs/mnist_sequential_quick.yaml --download
```

Use a fresh output root if those rule/seed/budget combinations already exist, since comparison rejects duplicate seeds within a group. The `.npz` archives contain model activations and the small transformed input sample used for the representation analysis. MNIST is loaded through torchvision; preserve the dataset and method references in the main README when using the examples.

