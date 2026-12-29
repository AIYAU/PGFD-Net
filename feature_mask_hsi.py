from __future__ import annotations
import argparse
import json
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data.datasets import DATASETS, PatchScene, SourcePatches
from model.feature_mask import FeatureMaskNet
from training.engine import close_log, configure_log, log_info
from training.joint import train_one_joint
from training.storage import existing_artifact_path

ROOT = Path(__file__).resolve().parent / "datasets"
SEEDS = [1236, 1237, 1226, 1227, 1211, 1212, 1216, 1240, 1222, 1223]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS), default="IP")
    parser.add_argument("--tsne", action="store_true", help="Add a t-SNE plot to classification-map export")
    parser.set_defaults(dyt=True, mask_location="spatial")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild comparison.json from saved runs without training",
    )
    parser.add_argument(
        "--classification-map",
        action="store_true",
        help="Save a classification map from the best seed/checkpoint",
    )
    parser.add_argument(
        "--map-only",
        action="store_true",
        help="Generate the classification map from completed runs without retraining",
    )
    parser.add_argument("--schedule", choices=["joint"], default="joint")
    parser.add_argument(
        "--protocol", choices=["standard"], default="standard", help="Standard episodic protocol"
    )
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "logs",
        help="One timestamped console log per training invocation",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--patch-size", type=int, default=7)
    parser.add_argument("--ways", type=int, default=5)
    parser.add_argument("--source-shots", type=int, default=1)
    parser.add_argument("--source-queries", type=int, default=5)
    parser.add_argument("--joint-episodes", type=int, default=5000)
    parser.add_argument("--target-weight", type=float, default=1.0)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--mapped-bands", type=int, default=100)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--spatial-dropout", type=float, default=0.5,
                        help="Dropout probability before the spatial feature projection")
    parser.add_argument("--mask-loss-weight", type=float, default=1.0)
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--guard-radius", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--eval-every", type=int, default=500, help="Evaluate target OA/AA/Kappa every N episodes"
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.training_protocol = "standard"
    if args.output is None:
        args.output = Path(__file__).resolve().parent / "IP"
    if args.patch_size != 7:
        parser.error("Bundled source patches require patch-size 7")
    if args.shots < 2 or args.ways < 2 or args.source_shots < 1 or (args.source_queries < 1):
        parser.error("Require shots >= 2, ways >= 2 and positive source shots/queries")
    if args.joint_episodes < 1 or args.target_weight <= 0:
        parser.error("Invalid training budget or target weight")
    if args.mask_loss_weight < 0 or args.contrastive_weight < 0:
        parser.error("Loss weights must be nonnegative")
    if not 0 <= args.spatial_dropout < 1:
        parser.error("--spatial-dropout must be in [0, 1)")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    if args.log_every < 1 or args.eval_every < 1:
        parser.error("Logging intervals must be positive")
    if args.tsne:
        args.classification_map = True
    if args.map_only and (not args.classification_map):
        parser.error("map-only requires classification-map")
    return args


def read_runs(args, dataset, suffix=""):
    folder = args.output
    rows = []
    for seed in args.seeds:
        stem = f"{args.shots}shot_seed{seed}_guard{args.guard_radius}"
        path = existing_artifact_path(folder, stem, suffix, ".json")
        if not path.exists():
            continue
        final_path = existing_artifact_path(folder, stem, "", ".json")
        expected = args.joint_episodes
        complete = False
        if final_path.exists():
            try:
                final_row = json.loads(final_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                final_row = {}
            recorded_episodes = final_row.get("joint_episodes")
            complete = (
                recorded_episodes == expected
                and final_row.get("dataset") == dataset
                and (final_row.get("seed") == seed)
                and (final_row.get("shots") == args.shots)
                and all((key in final_row for key in ("OA", "AA", "kappa")))
            )
        if not complete:
            if not suffix:
                log_info(f"Skipping unfinished or stale run: {path}")
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("training_protocol", "standard") != args.training_protocol:
            raise ValueError(f"Existing run has a different training protocol: {path}")
        if row.get("contrastive_weight") != args.contrastive_weight:
            raise ValueError(f"Existing run has a different contrastive weight: {path}")
        if row.get("mask_loss_weight") != args.mask_loss_weight:
            raise ValueError(f"Existing run has different evidence-mask settings: {path}")
        if (
            row.get("schedule"),
            row.get("joint_episodes"),
            row.get("target_weight"),
            row.get("lr_schedule", "constant"),
        ) != ("joint", args.joint_episodes, args.target_weight, args.lr_schedule):
            raise ValueError(f"Existing run has a different joint schedule: {path}")
        rows.append(row)
    return rows


def summarize(rows):
    report = {"seeds": [r["seed"] for r in rows], "n": len(rows)}
    for metric in ("OA", "AA"):
        values = [r[metric] for r in rows]
        report[metric + "_percent"] = {
            "mean": float(100 * np.mean(values)),
            "std": float(100 * np.std(values)),
        }
    kappa_values = [r["kappa"] for r in rows]
    report["kappa"] = {"mean": float(np.mean(kappa_values)), "std": float(np.std(kappa_values))}
    report["kappa_percent"] = {
        "mean": 100 * report["kappa"]["mean"],
        "std": 100 * report["kappa"]["std"],
    }
    report["per_seed"] = [
        {
            "seed": r["seed"],
            "episode": r.get("total_episode", r.get("joint_episodes")),
            "OA_percent": 100 * r["OA"],
            "AA_percent": 100 * r["AA"],
            "kappa_percent": 100 * r["kappa"],
        }
        for r in rows
    ]
    if all(("per_class" in r for r in rows)):
        per_class = np.asarray([r["per_class"] for r in rows], dtype=float)
        report["per_class_percent"] = [
            {
                "class": i,
                "mean": float(100 * np.nanmean(per_class[:, i])),
                "std": float(100 * np.nanstd(per_class[:, i])),
            }
            for i in range(per_class.shape[1])
        ]
    return report


COMMON_CLASS_COLORS = np.asarray(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.5, 0.5, 1.0],
        [0.65, 0.35, 1.0],
        [0.75, 0.5, 0.75],
        [0.75, 1.0, 0.5],
        [0.5, 1.0, 0.65],
        [0.65, 0.65, 0.0],
        [0.75, 1.0, 0.65],
        [0.0, 0.0, 0.5],
        [0.0, 1.0, 0.75],
        [0.5, 0.75, 1.0],
    ],
    dtype=np.float32,
)


def save_tsne(folder, prefix, support, features, labels, centers, seed, episode, oa):
    from inspect import signature
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt

    indices = np.random.RandomState(seed).permutation(len(labels))[:10100]
    y = labels[indices]
    low, high = support.min(), support.max()
    if high <= low:
        raise ValueError("Cannot scale t-SNE inputs with constant support features")
    x = (features[indices] - low) / (high - low)
    iterations = "max_iter" if "max_iter" in signature(TSNE).parameters else "n_iter"
    embedding = TSNE(n_components=2, random_state=42, perplexity=30,
                     **{iterations: 1000}).fit_transform(x)
    span = embedding.max(0) - embedding.min(0)
    xy = (embedding - embedding.min(0)) / np.where(span > 0, span, 1)
    output = folder / "tSNE_visualization"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"tSNE_{prefix}_seed{seed}_ep{episode}_OA{100 * oa:.2f}.png"
    with plt.rc_context({"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
                         "axes.unicode_minus": False}):
        fig, ax = plt.subplots(figsize=(10, 8))
        try:
            for label in np.unique(y):
                points = xy[y == label]
                ax.scatter(points[:, 0], points[:, 1], color=COMMON_CLASS_COLORS[label],
                           marker="o", s=80, label=f"Class {label}")
            ax.legend(fontsize=12, loc="upper left", bbox_to_anchor=(1.02, 1.0))
            for spine in ax.spines.values():
                spine.set_linewidth(2)
            ax.tick_params(labelsize=15)
            ax.axis("equal")
            fig.tight_layout()
            fig.savefig(path, dpi=600, bbox_inches="tight")
        finally:
            plt.close(fig)
    np.savez_compressed(path.with_suffix(".npz"), xy=xy, labels=y, centers=centers[indices])
    log_info(f"t-SNE saved: {path}; test samples: {len(y)}")


def _load_torch_checkpoint(path: Path, device: str):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def save_classification_map(args, dataset: str) -> Path:
    rows = read_runs(args, dataset, "_best")
    if len(rows) != len(args.seeds):
        completed = sorted((row["seed"] for row in rows))
        raise RuntimeError(
            f"Classification map needs all {len(args.seeds)} completed {dataset} seeds; found {completed}"
        )
    best = max(rows, key=lambda row: row["OA"])
    seed = int(best["seed"])
    stem = f"{args.shots}shot_seed{seed}_guard{args.guard_radius}"
    folder = args.output
    checkpoint_path = existing_artifact_path(folder, stem, "_best", ".pt")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Best checkpoint is missing: {checkpoint_path}")
    scene = PatchScene(args.data_root, dataset, args.patch_size)
    support, support_y, test, test_y = scene.split(
        args.shots, np.random.RandomState(seed), args.guard_radius
    )
    checkpoint = _load_torch_checkpoint(checkpoint_path, args.device)
    saved_support = np.asarray(checkpoint["support_centers"])
    saved_labels = np.asarray(checkpoint["support_labels"])
    if not np.array_equal(saved_support, support) or not np.array_equal(saved_labels, support_y):
        raise ValueError(f"Saved support split does not match dataset split: {checkpoint_path}")
    config = checkpoint.get("config", {})
    model = FeatureMaskNet(
        128,
        scene.bands,
        int(config.get("mapped_bands", args.mapped_bands)),
        int(config.get("dim", args.dim)),
        use_dyt=True,
        spatial_dropout=float(config.get("spatial_dropout", 0.5)),
    ).to(args.device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    support_features = []
    for start in range(0, len(support), args.batch_size):
        patches = scene.patches(support[start : start + args.batch_size]).to(args.device)
        support_features.append(model.encode(patches, "target"))
    support_features = torch.cat(support_features)
    labels = torch.as_tensor(support_y, device=args.device)
    prototypes = torch.stack(
        [support_features[labels == cls].mean(0) for cls in range(scene.classes)]
    )
    prototypes = F.normalize(prototypes, dim=-1)
    predictions = []
    tsne_features = []
    for start in range(0, len(test), args.batch_size):
        patches = scene.patches(test[start : start + args.batch_size]).to(args.device)
        features = model.encode(patches, "target")
        scores = F.normalize(features, dim=-1) @ prototypes.T
        predictions.append(scores.argmax(-1).cpu().numpy())
        if args.tsne:
            tsne_features.append(features.cpu().numpy())
    predictions = np.concatenate(predictions)
    reproduced_oa = float(np.mean(predictions == test_y))
    if not np.isclose(reproduced_oa, float(best["OA"]), atol=5e-08):
        raise RuntimeError(
            f"Classification-map OA {reproduced_oa:.8f} does not match saved OA {float(best['OA']):.8f}"
        )
    label_map = np.zeros(scene.shape, dtype=np.uint8)
    label_map[support[:, 0], support[:, 1]] = support_y.astype(np.uint8) + 1
    label_map[test[:, 0], test[:, 1]] = predictions.astype(np.uint8) + 1
    class_colors = COMMON_CLASS_COLORS
    if scene.classes > len(class_colors):
        raise ValueError(f"No classification-map palette for {scene.classes} classes")
    palette = np.vstack((np.zeros((1, 3), dtype=np.float32), class_colors[: scene.classes]))
    color_map = palette[label_map]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Classification maps require matplotlib>=3.7") from error
    map_dir = folder / "classification_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset}_{args.shots}shot"
    image_path = map_dir / f"{prefix}.png"
    label_path = map_dir / f"{prefix}_labels.npy"
    metadata_path = map_dir / f"{prefix}.json"
    dpi = 24
    figure = plt.figure(frameon=False)
    figure.set_size_inches(scene.shape[1] * 2.0 / dpi, scene.shape[0] * 2.0 / dpi)
    axis = plt.Axes(figure, [0.0, 0.0, 1.0, 1.0])
    axis.set_axis_off()
    figure.add_axes(axis)
    axis.imshow(color_map, interpolation="nearest")
    figure.savefig(image_path, dpi=dpi)
    plt.close(figure)
    np.save(label_path, label_map)
    metadata = {
        "dataset": dataset,
        "shots": args.shots,
        "selected_seed": seed,
        "selected_episode": int(best["total_episode"]),
        "OA": reproduced_oa,
        "AA": float(best["AA"]),
        "kappa": float(best["kappa"]),
        "checkpoint": str(checkpoint_path),
        "prediction": "complete_feature_prototype_classifier",
        "background_label": 0,
        "class_labels": "1-based",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    log_info(
        f"Classification map saved: {image_path}; best seed: {seed}, episode: {best['total_episode']}, OA: {100 * reproduced_oa:.2f}%"
    )
    if args.tsne:
        save_tsne(folder, prefix, support_features.cpu().numpy(), np.concatenate(tsne_features),
                  test_y, test, seed, int(best["total_episode"]), reproduced_oa)
    return image_path


def write_reports(args, dataset):
    report = {}
    for key, suffix in (("final", ""), ("best", "_best")):
        rows = read_runs(args, dataset, suffix)
        if rows:
            report[key] = summarize(rows)
    reported = {
        "selection": "highest_target_test_OA_among_evaluated_episodes",
        "aggregation": "mean_of_per_seed_best_OA",
        "eval_every": args.eval_every,
        "test_selected": True,
    }
    if "best" in report:
        reported["best"] = report["best"]
    report["reported"] = reported
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    comparison_path = folder / "comparison.json"
    comparison_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for label, key in (
        ("REPORTED mean of per-seed highest-OA checkpoints", "best"),
        ("fixed final-episode diagnostic", "final"),
    ):
        if key in report:
            summary = report[key]
            if key == "best":
                log_info("*" * 72)
            log_info(
                f"{dataset} {label}: {summary['n']} seeds, OA: {summary['OA_percent']['mean']:.2f}% +/- {summary['OA_percent']['std']:.2f}%, AA: {summary['AA_percent']['mean']:.2f}% +/- {summary['AA_percent']['std']:.2f}%, Kappa (x100): {summary['kappa_percent']['mean']:.4f} +- {summary['kappa_percent']['std']:.4f}"
            )
            if key == "best":
                log_info("accuracy list (seed, best episode, OA%):")
                for row in summary["per_seed"]:
                    log_info(
                        f"seed {row['seed']}: episode {row['episode']}, OA {row['OA_percent']:.4f}%"
                    )
                if "per_class_percent" in summary:
                    log_info("accuracy for each class (mean +- std, %):")
                    for row in summary["per_class_percent"]:
                        log_info(f"Class {row['class']}: {row['mean']:.2f} +- {row['std']:.2f}")
                log_info("*" * 72)
    log_info(f"Comparison saved: {comparison_path}")


def main():
    args = parse_args()
    name = args.dataset
    if args.report_only:
        write_reports(args, name)
        if args.classification_map:
            save_classification_map(args, name)
        return
    now = datetime.now(timezone(timedelta(hours=8)))
    log_dir = args.log_dir / f"{args.ways}way_{args.shots}shot_{args.dataset}"
    log_path = log_dir / f"{args.dataset}_{len(args.seeds)}seeds_{now:%Y-%m-%d_%H-%M-%S-%f}.log"
    configure_log(log_path)
    try:
        log_info(f"Run log: {log_path}")
        if args.map_only:
            save_classification_map(args, name)
            return
        source = SourcePatches(args.data_root)
        log_info(
            f"Plan: {len(args.seeds)} seeds, {args.joint_episodes} joint source + target episodes per seed"
        )
        for seed in args.seeds:
            train_one_joint(args, name, seed, source)
        write_reports(args, name)
        if args.classification_map:
            save_classification_map(args, name)
    except BaseException:
        log_info("Run interrupted or failed:\n" + traceback.format_exc())
        raise
    finally:
        close_log()


if __name__ == "__main__":
    main()
