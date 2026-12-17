"""GPU helpers.  Run `python gpu.py` to check whether TensorFlow can see your GPU."""
from __future__ import annotations

HELP = """How to get GPU support:
  * You need an NVIDIA GPU and a recent driver (check with `nvidia-smi`).
  * Linux or Windows WSL2:  pip install "tensorflow[and-cuda]"   (CUDA/cuDNN come with the pip package).
  * Native Windows: TensorFlow >= 2.11 has NO GPU support. Use WSL2 (recommended) or the Docker image
    tensorflow/tensorflow:latest-gpu.
  * Verify with: python gpu.py"""


def setup_gpu(mixed_precision: bool = True, require_gpu: bool = False) -> bool:
    """Configure TensorFlow for GPU use. Call it before building any model. Returns True if a GPU is used."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        msg = "TensorFlow cannot see a GPU, so everything would run on the CPU.\n" + HELP
        if require_gpu:
            raise SystemExit("ERROR: " + msg)
        print("WARNING: " + msg + "\n")
        return False

    for gpu in gpus:
        try:
            # Allocate GPU memory as needed instead of grabbing all of it at start-up.
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as err:  # GPUs were already initialised
            print(f"Could not enable memory growth: {err}")

    details = tf.config.experimental.get_device_details(gpus[0])
    name = details.get("device_name", "GPU")
    capability = tuple(details.get("compute_capability", (0, 0)))
    print(f"Using {len(gpus)} GPU(s): {name} (compute capability {capability[0]}.{capability[1]})")

    if mixed_precision:
        if capability >= (7, 0):  # Tensor Cores: float16 is much faster and uses less memory
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            print("Mixed precision (float16) enabled.")
        else:
            print("This GPU has no Tensor Cores, so mixed precision is left off.")
    return True


if __name__ == "__main__":
    import tensorflow as tf

    print("TensorFlow:", tf.__version__)
    print("Built with CUDA:", tf.test.is_built_with_cuda())
    if setup_gpu(mixed_precision=False):
        with tf.device("/GPU:0"):
            result = tf.reduce_sum(tf.random.normal((2048, 2048)) @ tf.random.normal((2048, 2048)))
        print("Test matrix multiplication on the GPU succeeded:", float(result) != 0.0)
