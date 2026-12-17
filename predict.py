"""Predict with a model saved by train.py.

Examples:
    python predict.py --model-dir output --image xray.png
    python predict.py --model-dir output --folder new_images/
    python predict.py --model-dir output --folder imgs/ --mask-dir masks/   (only if trained with --use-masks)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import tensorflow as tf

import data


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default="output", help="Folder written by train.py (model.keras + meta.json)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path of a single image")
    group.add_argument("--folder", help="Folder of images")
    p.add_argument("--mask", help="Mask for --image (only for models trained with --use-masks)")
    p.add_argument("--mask-dir", help="Folder of masks named like the images (models trained with --use-masks)")
    p.add_argument("--threshold", type=float, help="Decision threshold (default: value stored in meta.json)")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    model = tf.keras.models.load_model(model_dir / "model.keras", compile=False)
    img_size, use_masks = tuple(meta["img_size"]), meta["use_masks"]
    names, positive = meta["class_names"], meta["positive_class"]
    threshold = args.threshold if args.threshold is not None else meta["threshold"]

    if args.image:
        pairs = [(Path(args.image), Path(args.mask) if args.mask else None)]
    else:
        folder = Path(args.folder)
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in data.IMG_EXTS)
        masks = {}
        if args.mask_dir:
            masks = {p.stem.lower(): p for p in Path(args.mask_dir).iterdir() if p.is_file()}
        pairs = [(img, masks.get(img.stem.lower())) for img in images]
    if not pairs:
        sys.exit("No images found.")

    if use_masks and any(mask is None for _, mask in pairs):
        sys.exit("This model was trained with --use-masks, so every image needs a mask "
                 "(--mask or --mask-dir). Otherwise retrain without --use-masks.")

    print(f"Classes: {names} | P({positive}) is the model output | threshold = {threshold}")
    for i in range(0, len(pairs), args.batch_size):
        chunk = pairs[i:i + args.batch_size]
        batch = tf.stack([
            tf.cast(data.load_image(str(img), str(mask) if mask else "", img_size, use_masks), tf.float32)
            for img, mask in chunk
        ])
        probs = model.predict(batch, verbose=0).ravel()
        for (img, _), prob in zip(chunk, probs):
            label = names[int(prob >= threshold)]
            print(f"{img.name}: {label}  (P({positive}) = {prob:.3f})")
    print("\nFor learning/research only - not a medical diagnosis.")


if __name__ == "__main__":
    main()
