"""Data utilities: find images (and optional lung masks), split them, build tf.data pipelines.

Expected layout under --data-dir (folder names are case-sensitive):

    data-dir/
        Normal/images/*.png   (+ Normal/masks/*.png  only when --use-masks is used)
        COVID/images/*.png    (+ COVID/masks/*.png)

If a class folder has no "images" sub-folder, images are read directly from the class folder.
Images and masks are paired by file name (without extension), not by sort order.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

# Label 0 = Normal, label 1 = COVID. COVID is the "positive" class, so recall = sensitivity to COVID.
CLASS_NAMES = ["Normal", "COVID"]
IMG_EXTS = (".png", ".jpg", ".jpeg")


@dataclass
class Sample:
    image: str
    mask: str  # empty string when masks are not used
    label: int


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def find_class_samples(class_dir, label: int, use_masks: bool, max_samples, rng: random.Random) -> list[Sample]:
    class_dir = Path(class_dir)
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Class folder not found: {class_dir}")

    img_dir = class_dir / "images"
    if not img_dir.is_dir():
        img_dir = class_dir
    images = _list_images(img_dir)

    if use_masks:
        msk_dir = class_dir / "masks"
        if not msk_dir.is_dir():
            raise FileNotFoundError(f"--use-masks was set but there is no 'masks' folder in {class_dir}")
        masks = {p.stem.lower(): p for p in _list_images(msk_dir)}
        samples = [
            Sample(str(img), str(masks[img.stem.lower()]), label)
            for img in images
            if img.stem.lower() in masks
        ]
        skipped = len(images) - len(samples)
        if skipped:
            print(f"WARNING: {skipped} images in {class_dir} have no mask with the same name and were skipped.")
    else:
        samples = [Sample(str(img), "", label) for img in images]

    if not samples:
        raise ValueError(f"No usable images found in {class_dir}")

    rng.shuffle(samples)
    if max_samples:
        samples = samples[:max_samples]
    print(f"{CLASS_NAMES[label]}: using {len(samples)} images from {class_dir}")
    return samples


def build_splits(base_dir, use_masks: bool, max_per_class, val_size: float, test_size: float, seed: int):
    """Return stratified (train, val, test) lists of Sample. Sampling and splitting are seeded."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    for label, name in enumerate(CLASS_NAMES):
        samples += find_class_samples(Path(base_dir) / name, label, use_masks, max_per_class, rng)

    train_val, test = train_test_split(
        samples, test_size=test_size, stratify=[s.label for s in samples], random_state=seed
    )
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1.0 - test_size),
        stratify=[s.label for s in train_val],
        random_state=seed,
    )
    return train, val, test


def class_weights(samples: list[Sample]) -> dict[int, float]:
    counts = np.bincount([s.label for s in samples], minlength=len(CLASS_NAMES))
    total = counts.sum()
    return {i: float(total / (len(counts) * c)) for i, c in enumerate(counts) if c > 0}


def load_image(image_path, mask_path, img_size, use_masks: bool):
    """Decode + resize one image (optionally zeroing everything outside the lung mask). Returns uint8 HxWx3.

    Works both eagerly (predict.py) and inside tf.data (training), so train/inference preprocessing match.
    """
    import tensorflow as tf

    img = tf.io.decode_image(tf.io.read_file(image_path), channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size, antialias=True)
    if use_masks:
        msk = tf.io.decode_image(tf.io.read_file(mask_path), channels=1, expand_animations=False)
        msk = tf.image.resize(msk, img_size, method="nearest")
        img = img * tf.cast(msk > 127, img.dtype)
    return tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8)


def make_dataset(samples: list[Sample], img_size, batch_size: int, training: bool,
                 use_masks: bool, seed: int = 42, cache: bool = True):
    """tf.data pipeline: parallel decoding, uint8 cache in RAM, async prefetch so the GPU is never starved."""
    import tensorflow as tf

    autotune = tf.data.AUTOTUNE
    images = [s.image for s in samples]
    masks = [s.mask for s in samples]
    labels = np.array([s.label for s in samples], dtype=np.float32)[:, None]

    def _load(image_path, mask_path, label):
        return load_image(image_path, mask_path, img_size, use_masks), label

    ds = tf.data.Dataset.from_tensor_slices((images, masks, labels))
    ds = ds.map(_load, num_parallel_calls=autotune)
    if cache:
        ds = ds.cache()  # cached as uint8 (small); augmentation happens later, inside the model
    if training:
        ds = ds.shuffle(min(len(samples), 1024), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=autotune)
    return ds.batch(batch_size).prefetch(autotune)
