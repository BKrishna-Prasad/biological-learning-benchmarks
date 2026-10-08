# Learning rules and comparability

## Networks

All inputs are `(batch, 1, 32, 32)`. LeNet stages are:

1. `Conv2d(1,6,5)`, ReLU, 2×2 pooling: 6×14×14.
2. `Conv2d(6,16,5)`, ReLU, 2×2 pooling: 16×5×5.
3. `Conv2d(16,120,5)`, ReLU, flatten: 120.
4. `Linear(120,latent_dim)`, ReLU: `latent_dim`.
5. `Linear(latent_dim,10)`: 10 scores.

Average pooling is the default for every rule. Max pooling is an explicit option applied to every rule. The MLP flattens the same images and uses configurable ReLU hidden layers. Neither option implements the complete 1998 LeNet-5 specification, including its nonlinearities and output units.

BP and PC use the same stages and initialization. For FF, the convolutional input has eleven channels (image plus ten one-hot label planes), or the MLP input has 1,024 image features plus ten label features. FF's final stage also has a ReLU. Parameter counts are recorded separately. The first layer has extra parameters in FF, so parameter matching is approximate.

## Backpropagation

For output scores `z` and one-hot targets `y`, the matched default objective is:

```text
L = mean_over_samples(0.5 * sum_over_classes((z - y)^2))
```

The optimizer differentiates the entire feedforward network. `supervised_loss: cross_entropy` is available for BP-only studies. PC rejects this setting because its implemented energy assumes squared errors. Comparison commands reject runs with differing supervised-loss settings.

## Forward-Forward

Each observed image generates a positive example with its correct class code and a negative example with a uniformly sampled incorrect class code. A wrong label is always different from the true label, including during sequential learning when candidates still span all ten classes.

Let `h_l` denote a stage's ReLU activation after any pooling and flattening. The stage goodness and local loss are:

```text
g_l = mean_over_features(h_l^2)
L_l = 0.5 * [mean(softplus(threshold - g_positive))
             + mean(softplus(g_negative - threshold))]
```

Before the first stage and between stages, each sample is normalized by `sqrt(mean(features^2) + 1e-8)`, taking the mean over all channels and spatial dimensions. Mean-square goodness and RMS normalization keep scales manageable across differently sized stages. They differ from sum-square goodness and unit-length normalization in some FF formulations. Cite Hinton's FF method and state these choices when reporting results.

Each block receives detached activations. Local gradients therefore cannot traverse earlier stages. All stage gradients are computed using the batch's pre-update activations, followed by one optimizer update per stage. A dataset epoch visits all stages once per batch; the implementation does not train each layer to convergence before advancing to the next.

Prediction tries every candidate label, sums stage goodness, and chooses the largest score. These scores are not calibrated probabilities. Evaluation never uses the true label as an input.

The repeated spatial label planes make class information globally available to the first convolution. They also introduce potential shortcuts and extra parameters. A classification study should evaluate that design choice rather than infer generic properties of FF from this one variant.

## Predictive coding

The implemented model is a supervised, feedforward predictive-coding network with input clamped to `x`, output clamped to a one-hot `y`, and free hidden beliefs `v_l`. A feedforward pass initializes the hidden beliefs. For fixed weights, it minimizes:

```text
E(v, theta) = 0.5 * sum_l ||v_l - f_l(v_(l-1); theta_l)||^2
epsilon_l = v_l - f_l(v_(l-1); theta_l)
```

The output error uses `y - f_L(v_(L-1))`. Each inference iteration computes all errors from the current beliefs and updates the hidden states simultaneously:

```text
v_l <- v_l + eta * [J_(l+1)^T epsilon_(l+1) - epsilon_l]
```

`J_(l+1)` is the Jacobian of the next stage with respect to its input. Local vector-Jacobian products use PyTorch autograd. Inference gradients are per sample, without batch averaging, so their step-size convention does not change with batch size. Weights stay fixed during inference. Beliefs are detached after each iteration, so no gradient propagates through the relaxation history.

After the configured number of iterations, the energy is recomputed at the final beliefs. Each stage differentiates its own squared prediction error with detached adjacent beliefs, averaging parameter gradients over the batch. The shared optimizer updates weights once. There is no switch to backpropagation if inference fails.

This follows the squared-error predictive-coding formulation discussed by Whittington & Bogacz and Rosenbaum. It uses finite, simultaneous relaxation and consistent final-state errors, rather than claiming equality with BP gradients. It does not implement the fixed-prediction approximation, independent feedback weights, precision learning, generative sampling, or spiking neurons. Symmetric feedback through the stage Jacobians remains a biological limitation. Prediction and representation extraction use a feedforward pass without label-dependent relaxation.

## Data and budgets

MNIST's training partition is split into training and validation by class using `split_seed`. Approximately 10% of each class forms validation. The official test partition is never used to fit weights or choose checkpoints. The final checkpoint is the last epoch, not the best test score.

Subset limits use per-class random orders and round-robin selection. Under a fixed split seed, training subsets are nested as the budget increases. Training seeds control initialization and shuffling while leaving the selected data unchanged. Image resizing precedes fixed normalization with mean 0.1307 and standard deviation 0.3081. These constants are the MNIST convention; they are not estimated from validation or test examples.

An example presentation is one original training image delivered to a batch. FF's positive and negative views are counted separately in `work` but do not double the unique-data budget. PC's repeated inference operations do not count as additional observed images. Epochs, example presentations, unique training examples, optimizer steps, and inference iterations measure different aspects of training.

## Metrics and timing

Predictions determine accuracy and the confusion matrix. Macro precision, recall, and F1 average over classes present in the evaluated labels; undefined precision for a class with no predictions is zero. Standard ten-class evaluation includes every class. Per-task evaluation includes only that task's target classes while predictions can still be any class.

Training objectives are sample-weighted means across batches. PC reports the sum of local error energies; FF reports the mean of local goodness losses. These objectives have different scales and meanings. Supervised evaluation loss is provided for BP/PC only.

Training wall time includes batch iteration, host-to-device transfer, inference/gradient work, and optimizer steps. CUDA timing explicitly synchronizes before and after each measured phase. Validation, test prediction, downloads, and activation extraction are recorded separately. Timing is not a measurement of hardware energy consumption or biological efficiency.

## Representation geometry

The same class-balanced test sample IDs and order are used across rules. Raw stage activations are flattened per example. FF extraction uses its training normalization path, with a configurable label-conditioning policy. The default `neutral` supplies zero label channels, `predicted` uses model-selected labels, and `true_label` supplies targets for a conditional diagnostic. Comparisons of true-label-conditioned FF and image-only BP/PC can reflect the supplied label information.

Correlation RDM entries are `1 - Pearson correlation` between activation vectors, using feature centering within each sample. Constant vectors have undefined off-diagonal correlation distances. The other supported RDM is mean squared Euclidean distance per feature, consistent with the dimension-normalized Euclidean convention used in representational similarity analysis. Similarities compare the finite upper triangles of sample-aligned RDMs.

PCA, t-SNE, metric MDS, and UMAP are descriptive projections. The geometry-path analysis computes angular distances between uncentered, vectorized squared-Euclidean layer RDMs, includes a one-hot label RDM, and embeds those distances with metric MDS. Zero-norm RDMs make this analysis unavailable. A two-dimensional trajectory may distort distances and does not measure biological similarity, interpretability, or disentanglement.

## Sequential protocol

Training visits disjoint digit groups in the configured order. Only current-task data are available for updates. Labels retain their global digit IDs; no per-task remapping or test-time masking occurs. The model remains the same across stages. By default, Adam's state persists; `reset_optimizer: true` changes this explicitly.

With post-task accuracy matrix `A`, row `i` follows training task `i`, and column `j` evaluates task `j`. The primary signed drop for an earlier task is `A[j,j] - A[T-1,j]`. The mean excludes the final task. Backward transfer is the negative of this mean. Maximum past drop uses `max(A[j:,j]) - A[T-1,j]` and also excludes the final task. These statistics use post-task endpoints, while epochwise histories allow finer inspection. Future-task scores are recorded for diagnosis and do not enter forgetting estimates before their training stage.

All accuracy values in machine-readable records are fractions. A drop of 0.2 means 20 percentage points, not a relative 20% decline.

