# Chest X-ray classifier (Normal vs COVID)

A TensorFlow/Keras project that classifies chest X-ray images as **Normal** or **COVID**.
It trains on the **GPU** when TensorFlow can see one, and falls back to the CPU otherwise.

> For learning and research only. This is not a medical device and must not be used for diagnosis.

## 1. Setup (with GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python gpu.py        # must print your GPU name; "Using 1 GPU(s): ..."
```

GPU requirements:

- An NVIDIA GPU with an up-to-date driver (`nvidia-smi` should work).
- **Linux or Windows WSL2**: `pip install "tensorflow[and-cuda]"` is enough (CUDA and cuDNN are included).
- **Native Windows has no GPU support** in TensorFlow 2.11 and later. Use WSL2 (recommended) or the Docker image
  `tensorflow/tensorflow:latest-gpu`.
- Apple Silicon: install `tensorflow` plus Apple's `tensorflow-metal` plugin instead.
- If you run out of GPU memory, lower `--batch-size`.

Pass `--require-gpu` to `train.py` to stop with an error instead of silently training on the CPU.

## 2. Dataset layout

```
dataset/
  Normal/images/*.png      Normal/masks/*.png   (masks are optional)
  COVID/images/*.png       COVID/masks/*.png
```

This matches the COVID-19 Radiography Database layout. Images and masks are paired by file name.

## 3. Train

```bash
python train.py --data-dir /path/to/dataset --require-gpu
```

Useful options: `--model densenet|cnn`, `--max-per-class 0` (use all images), `--epochs`, `--batch-size`,
`--use-masks`, `--no-pretrained` (see `python train.py --help`).

Outputs in `output/`: `model.keras`, `meta.json`, `training_curves.png`, and for both the validation and test sets
a classification report, `*_metrics.json` and a confusion matrix. **Report the test numbers**, since the test set is
never used for early stopping or tuning.

## 4. Predict

```bash
python predict.py --model-dir output --image xray.png
python predict.py --model-dir output --folder new_images/
```

## Notes

- `--use-masks` zeros everything outside the lungs, which reduces the chance that the model learns background or
  label artifacts instead of lung findings. The catch: new images then need masks too (`--mask` / `--mask-dir`),
  so it is off by default.
- `densenet` (ImageNet transfer learning, 2 phases) is usually much more accurate than `cnn` (small network from scratch).
- Data is split into stratified train/validation/test sets (70/15/15) with a fixed seed for reproducibility.
