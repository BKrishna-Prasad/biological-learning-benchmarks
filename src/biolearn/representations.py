"""Activation extraction, representational dissimilarity, and descriptive embeddings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .artifacts import write_json
from .data import targets


@torch.no_grad()
def extract(model, dataset, samples_per_class, device, conditioning="neutral", batch_size=64):
    labels = targets(dataset)
    groups = [torch.where(labels == c)[0][:samples_per_class].tolist() for c in range(10)]
    if any(len(g) != samples_per_class for g in groups):
        raise ValueError("Representation sample budget exceeds a test class's available examples")
    indices = [i for group in groups for i in group]
    if len(indices) < 3:
        raise ValueError("Representation analysis needs at least three examples")
    model.eval()
    feature_batches = {}
    output_labels, sample_ids = [], []
    for start in range(0, len(indices), batch_size):
        local_ids = indices[start : start + batch_size]
        x = torch.stack([dataset[i][0] for i in local_ids]).to(device)
        y = torch.tensor([dataset[i][1] for i in local_ids], dtype=torch.long, device=device)
        condition = None
        if model.is_ff:
            if conditioning == "true_label":
                condition = y
            elif conditioning == "predicted":
                condition = model(x).argmax(1)
            elif conditioning != "neutral":
                raise ValueError(f"Unknown FF conditioning: {conditioning}")
        for name, value in model.representations(x, condition).items():
            feature_batches.setdefault(name, []).append(value.cpu().numpy())
        output_labels.extend(y.cpu().tolist())
        sample_ids.extend(int(dataset.indices[i]) for i in local_ids)
    features = {k: np.concatenate(v) for k, v in feature_batches.items()}
    return {"labels": np.array(output_labels), "sample_ids": np.array(sample_ids), **features}


def rdm(features, method="correlation"):
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 3 or not np.isfinite(x).all():
        raise ValueError("RDM input must be finite (samples, features), with >= 3 samples")
    if method == "correlation":
        centered = x - x.mean(1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        valid = norms > 1e-12
        scaled = centered / np.maximum(norms[:, None], 1e-12)
        matrix = 1 - np.clip(scaled @ scaled.T, -1, 1)
        matrix[~valid, :] = np.nan
        matrix[:, ~valid] = np.nan
    elif method == "squared_euclidean":
        norm = (x * x).sum(1)
        matrix = np.maximum(norm[:, None] + norm[None, :] - 2 * x @ x.T, 0) / x.shape[1]
    else:
        raise ValueError(f"Unknown RDM method: {method}")
    np.fill_diagonal(matrix, 0)
    return matrix


def vectorize(matrix):
    return matrix[np.triu_indices(len(matrix), k=1)]


def rdm_similarity(left, right):
    """Pearson correlation over jointly finite upper-triangle distances."""
    a, b = vectorize(left), vectorize(right)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3 or np.std(a[valid]) < 1e-12 or np.std(b[valid]) < 1e-12:
        return None
    return float(np.corrcoef(a[valid], b[valid])[0, 1])


def embed(features, method="pca", seed=42):
    from sklearn.decomposition import PCA
    from sklearn.manifold import MDS, TSNE

    x = np.asarray(features, dtype=float)
    if min(x.shape) < 2:
        raise ValueError("Embedding requires >= 2 samples and >= 2 features")
    if method == "pca":
        return PCA(n_components=2, svd_solver="full").fit_transform(x)
    if method == "tsne":
        reduced = PCA(n_components=min(50, *x.shape), svd_solver="full").fit_transform(x)
        return TSNE(
            n_components=2,
            perplexity=min(30, max(1, (len(x) - 1) / 3)),
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(reduced)
    if method == "mds":
        return MDS(
            n_components=2, random_state=seed, n_init=4, normalized_stress="auto"
        ).fit_transform(x)
    if method == "umap":
        if len(x) < 3:
            raise ValueError("UMAP requires at least three samples")
        try:
            from umap import UMAP
        except ImportError as error:
            raise ValueError("UMAP requires: pip install '.[umap]'") from error
        return UMAP(
            n_components=2, random_state=seed, n_neighbors=min(15, len(x) - 1)
        ).fit_transform(x)
    raise ValueError(f"Unknown embedding method: {method}")


def _load_run(path):
    path = Path(path)
    record = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if not record.get("representations"):
        raise ValueError(f"{path}: no representations saved")
    arrays = dict(np.load(path / record["representations"]["path"], allow_pickle=False))
    return path, record, arrays


def analyze(paths, output, method="pca", rdm_method="correlation", layer="hidden"):
    """Compare only aligned samples with the same FF-conditioning protocol."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [_load_run(p) for p in paths]
    if not runs:
        raise ValueError("Provide at least one run")
    reference = runs[0][2]
    reference_record = runs[0][1]
    conditioning = {
        r[1]["representations"]["conditioning"]
        for r in runs
        if r[1]["config"]["rule"] == "forward_forward"
    }
    if len(conditioning) > 1:
        raise ValueError("Cannot combine different FF-conditioning protocols")
    for _, record, arrays in runs:
        if layer not in arrays:
            raise ValueError(
                f"Layer {layer!r} unavailable; choose from {record['representations']['layers']}"
            )
        if record["config"]["data"]["name"] != reference_record["config"]["data"]["name"]:
            raise ValueError("Representations must come from the same dataset")
        if (
            record["config"]["data"]["split_seed"]
            != reference_record["config"]["data"]["split_seed"]
        ):
            raise ValueError("Representations must share the dataset split seed")
        if record["config"]["sequential"] != reference_record["config"]["sequential"]:
            raise ValueError("Representations must use the same standard/sequential protocol")
        if not np.array_equal(arrays["sample_ids"], reference["sample_ids"]) or not np.array_equal(
            arrays["labels"], reference["labels"]
        ):
            raise ValueError("Representations must use identical examples in identical order")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(runs), 2, figsize=(10, 3.4 * len(runs)), squeeze=False, constrained_layout=True
    )
    rdms, embeddings, labels = {}, {}, []
    detail = []
    for i, (path, record, arrays) in enumerate(runs):
        label = f"{record['config']['rule']} / seed {record['config']['seed']}"
        key = f"run{i}"
        labels.append(label)
        matrix = rdm(arrays[layer], rdm_method)
        dims = embed(arrays[layer], method, record["config"]["seed"])
        rdms[key], embeddings[key] = matrix, dims
        ax = axes[i, 0]
        plot = ax.scatter(
            dims[:, 0],
            dims[:, 1],
            c=arrays["labels"],
            cmap="tab10",
            vmin=-0.5,
            vmax=9.5,
            s=16,
            alpha=0.8,
        )
        ax.set_title(f"{label}: {method.upper()} ({layer})")
        ax.set_xlabel("Embedding coordinate 1")
        ax.set_ylabel("Embedding coordinate 2")
        fig.colorbar(plot, ax=ax, ticks=range(10), label="Class")
        image = axes[i, 1].imshow(
            matrix, cmap="magma_r", vmin=0, vmax=2 if rdm_method == "correlation" else None
        )
        axes[i, 1].set_title(f"{rdm_method.replace('_', ' ')} RDM")
        axes[i, 1].set_xlabel("Sample (grouped by class)")
        axes[i, 1].set_ylabel("Sample")
        fig.colorbar(image, ax=axes[i, 1])
        detail.append(
            {
                "run": path.name,
                "layer": layer,
                "undefined_rdm_pairs": int((~np.isfinite(vectorize(matrix))).sum()),
                "conditioning": record["representations"]["conditioning"],
            }
        )
    fig.savefig(destination / "representations.png", dpi=160)
    plt.close(fig)
    similarity = [
        [rdm_similarity(rdms[f"run{i}"], rdms[f"run{j}"]) for j in range(len(runs))]
        for i in range(len(runs))
    ]
    write_json(
        destination / "representations.json",
        {
            "embedding": method,
            "rdm_method": rdm_method,
            "layer": layer,
            "runs": detail,
            "labels": labels,
            "rdm_pearson_similarity": similarity,
            "interpretation": "Descriptive geometry; embeddings do not establish disentanglement.",
        },
    )
    np.savez_compressed(
        destination / "analysis.npz", **rdms, **{f"embedding_{k}": v for k, v in embeddings.items()}
    )
    geometry_path(runs, destination)
    return destination


def geometry_path(runs, destination):
    """MDS of angular distances between squared-Euclidean layer RDM vectors."""
    import matplotlib.pyplot as plt
    from sklearn.manifold import MDS

    vectors, names, segments = [], [], []
    for i, (_, record, arrays) in enumerate(runs):
        start = len(vectors)
        for layer in record["representations"]["layers"]:
            vectors.append(vectorize(rdm(arrays[layer], "squared_euclidean")))
            names.append(f"run{i}/{layer}")
        segments.append((start, len(vectors)))
    label_codes = np.eye(10)[runs[0][2]["labels"]]
    vectors.append(vectorize(rdm(label_codes, "squared_euclidean")))
    names.append("labels")
    vectors = np.stack(vectors)
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms < 1e-12):
        (destination / "geometry_path.png").unlink(missing_ok=True)
        write_json(
            destination / "geometry_path.json",
            {
                "available": False,
                "reason": "A layer RDM has zero norm; angular geometry is undefined",
            },
        )
        return
    vectors /= norms[:, None]
    angles = np.arccos(np.clip(vectors @ vectors.T, -1, 1))
    angles = (angles + angles.T) / 2
    np.fill_diagonal(angles, 0)
    coords = MDS(
        n_components=2,
        dissimilarity="precomputed",
        random_state=42,
        n_init=4,
        normalized_stress="auto",
    ).fit_transform(angles)
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for i, (start, stop) in enumerate(segments):
        record = runs[i][1]
        (line,) = ax.plot(
            coords[start:stop, 0],
            coords[start:stop, 1],
            "o-",
            label=f"{record['config']['rule']} / {record['config']['seed']}",
        )
        for j in range(start, stop):
            ax.annotate(
                names[j].split("/")[1],
                coords[j],
                fontsize=8,
                xytext=(4, -12 if i % 2 == 0 else 4),
                textcoords="offset points",
                color=line.get_color(),
            )
    ax.scatter(*coords[-1], marker="*", s=160, c="black", label="Label RDM")
    ax.set_title("Layer RDM geometry (MDS of angular distances)")
    ax.set_xlabel("MDS coordinate 1")
    ax.set_ylabel("MDS coordinate 2")
    ax.margins(x=0.15, y=0.12)
    ax.legend(fontsize=8)
    fig.savefig(destination / "geometry_path.png", dpi=160)
    plt.close(fig)
    write_json(
        destination / "geometry_path.json",
        {
            "available": True,
            "names": names,
            "angular_distances": angles.tolist(),
            "embedding": coords.tolist(),
            "note": "Each layer uses mean squared Euclidean distances per feature.",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run directories containing representations.npz")
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer", default="hidden")
    parser.add_argument("--embedding", choices=["pca", "tsne", "mds", "umap"], default="pca")
    parser.add_argument(
        "--rdm", choices=["correlation", "squared_euclidean"], default="correlation"
    )
    args = parser.parse_args()
    try:
        print(analyze(args.runs, args.output, args.embedding, args.rdm, args.layer))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
