"""Train a chest X-ray classifier (Normal vs COVID). Uses the GPU automatically when TensorFlow can see one.

Example:
    python train.py --data-dir /path/to/dataset --model densenet --require-gpu
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, roc_auc_score

import data
import gpu
import network


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Folder containing the Normal/ and COVID/ class folders")
    p.add_argument("--out-dir", default="output", help="Where the model, plots and reports are saved")
    p.add_argument("--model", choices=["densenet", "cnn"], default="densenet")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20, help="Max epochs (early stopping may end sooner)")
    p.add_argument("--finetune-epochs", type=int, default=10, help="densenet only; 0 disables fine-tuning")
    p.add_argument("--unfreeze-layers", type=int, default=60, help="densenet only: layers unfrozen in fine-tuning")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-5)
    p.add_argument("--max-per-class", type=int, default=1000, help="0 = use every image")
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--use-masks", action="store_true",
                   help="Zero out everything outside the lungs using the masks/ folders. "
                        "Prediction then also needs a mask for each image.")
    p.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights (densenet)")
    p.add_argument("--no-mixed-precision", action="store_true", help="Disable float16 mixed precision on GPU")
    p.add_argument("--require-gpu", action="store_true", help="Stop with an error instead of falling back to CPU")
    p.add_argument("--no-cache", action="store_true", help="Do not cache decoded images in RAM")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def make_callbacks(out_dir: Path, tag: str):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        tf.keras.callbacks.CSVLogger(str(out_dir / f"log_{tag}.csv")),
    ]


def merge_histories(histories):
    merged = {}
    for h in histories:
        for key, values in h.items():
            merged.setdefault(key, []).extend(values)
    return merged


def plot_history(history, path: Path, boundary=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(axes, [("loss", "Loss"), ("accuracy", "Accuracy"), ("auc", "AUC")]):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        if boundary:
            ax.axvline(boundary - 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(model, ds, samples, out_dir: Path, name: str):
    """Full evaluation: report, confusion matrix, ROC-AUC. The dataset must not be shuffled."""
    y_true = np.array([s.label for s in samples])
    probs = model.predict(ds, verbose=0).ravel()
    y_pred = (probs >= 0.5).astype(int)

    report_txt = classification_report(y_true, y_pred, target_names=data.CLASS_NAMES, digits=4)
    report = classification_report(y_true, y_pred, target_names=data.CLASS_NAMES, output_dict=True)
    auc = float(roc_auc_score(y_true, probs))
    print(f"\n=== {name} results ({len(samples)} images) ===\n{report_txt}ROC-AUC: {auc:.4f}")

    (out_dir / f"{name}_report.txt").write_text(report_txt + f"\nROC-AUC: {auc:.4f}\n")
    (out_dir / f"{name}_metrics.json").write_text(json.dumps({"roc_auc": auc, **report}, indent=2))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=data.CLASS_NAMES).plot(
        ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix ({name})")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    gpu.setup_gpu(mixed_precision=not args.no_mixed_precision, require_gpu=args.require_gpu)
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_size = (args.img_size, args.img_size)

    train_s, val_s, test_s = data.build_splits(
        args.data_dir, args.use_masks, args.max_per_class or None, args.val_size, args.test_size, args.seed)
    print(f"Split: train={len(train_s)}  val={len(val_s)}  test={len(test_s)}")

    cache = not args.no_cache
    train_ds = data.make_dataset(train_s, img_size, args.batch_size, True, args.use_masks, args.seed, cache)
    val_ds = data.make_dataset(val_s, img_size, args.batch_size, False, args.use_masks, args.seed, cache)
    test_ds = data.make_dataset(test_s, img_size, args.batch_size, False, args.use_masks, args.seed, cache)
    weights = data.class_weights(train_s)

    model, backbone = network.build_model(args.model, img_size, pretrained=not args.no_pretrained)
    model.summary()

    print("\n=== Phase 1: training" + (" the new head (backbone frozen)" if backbone is not None else "") + " ===")
    network.compile_model(model, args.lr)
    first = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                      class_weight=weights, callbacks=make_callbacks(out_dir, "phase1"))
    histories, boundary = [first.history], None

    if backbone is not None and args.finetune_epochs > 0:
        print("\n=== Phase 2: fine-tuning the top of the backbone ===")
        boundary = len(first.epoch)
        network.unfreeze_top(backbone, args.unfreeze_layers)
        network.compile_model(model, args.finetune_lr)
        second = model.fit(train_ds, validation_data=val_ds, epochs=args.finetune_epochs,
                           class_weight=weights, callbacks=make_callbacks(out_dir, "finetune"))
        histories.append(second.history)

    plot_history(merge_histories(histories), out_dir / "training_curves.png", boundary)
    evaluate(model, val_ds, val_s, out_dir, "validation")
    evaluate(model, test_ds, test_s, out_dir, "test")  # untouched during training: the number to report

    model.save(out_dir / "model.keras")
    (out_dir / "meta.json").write_text(json.dumps({
        "model": args.model,
        "img_size": list(img_size),
        "class_names": data.CLASS_NAMES,
        "positive_class": data.CLASS_NAMES[1],
        "threshold": 0.5,
        "use_masks": args.use_masks,
    }, indent=2))
    print(f"\nSaved model and reports to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
