"""Quantize the folded CNN to INT8 and export FPGA memory/reference files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


INPUT_SCALE = 1.0 / 128.0
CLASS_NAMES = ("Clean", "Dusty")


def load_data(data_dir: Path, name: str) -> np.ndarray:
    path = data_dir / f"X_{name}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run ml/prepare_data.py first.")
    data = np.load(path)
    if data.ndim != 4 or data.shape[1:] != (3, 28, 28):
        raise ValueError(f"Expected {path} to have shape (N, 3, 28, 28), got {data.shape}")
    if data.size and (data.min() < 0 or data.max() > 127):
        raise ValueError(f"Expected input pixels in [0, 127] in {path}")
    return data.astype(np.int64)


def load_weights(path: Path) -> tuple[np.ndarray, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run ml/train_cnn.py first.")
    with np.load(path) as archive:
        required = ("conv_w", "conv_b", "fc_w", "fc_b")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"{path} is missing arrays: {', '.join(missing)}")
        values = tuple(np.asarray(archive[key], dtype=np.float64) for key in required)
    expected = ((8, 3, 3, 3), (8,), (2, 288), (2,))
    for key, value, shape in zip(required, values, expected):
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} shape or values in {path}: {value.shape}")
    return values


def quantize_weights(weights: np.ndarray) -> tuple[np.ndarray, float]:
    maximum = float(np.max(np.abs(weights)))
    if maximum == 0.0:
        return np.zeros(weights.shape, dtype=np.int8), 1.0
    scale = maximum / 127.0
    return np.clip(np.rint(weights / scale), -127, 127).astype(np.int8), scale


def quantize_bias(bias: np.ndarray, scale: float, name: str) -> np.ndarray:
    values = np.rint(bias / scale)
    limits = np.iinfo(np.int32)
    if np.any(values < limits.min) or np.any(values > limits.max):
        raise OverflowError(f"{name} cannot be represented as signed int32.")
    return values.astype(np.int32)


def conv_accumulator(
    inputs: np.ndarray, weights: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(
        inputs, window_shape=(3, 3), axis=(2, 3)
    )[:, :, ::2, ::2, :, :]
    accum = np.einsum("ncyxij,ocij->noyx", windows, weights, optimize=True)
    return accum + bias[None, :, None, None]


def quantized_forward(
    inputs: np.ndarray,
    conv_w: np.ndarray,
    conv_b: np.ndarray,
    fc_w: np.ndarray,
    conv_scale: float,
    activation_scale: float,
    fc_scale: float,
    fc_bias: np.ndarray,
) -> np.ndarray:
    conv = conv_accumulator(inputs, conv_w.astype(np.int64), conv_b.astype(np.int64))
    conv = conv.astype(np.float64) * (
        INPUT_SCALE * conv_scale / activation_scale
    )
    activated = np.clip(np.rint(np.maximum(conv, 0.0)), 0, 127).astype(np.int64)
    pooled = activated[:, :, :12, :12].reshape(
        len(inputs), 8, 6, 2, 6, 2
    ).max(axis=(3, 5))
    flattened = pooled.reshape(len(inputs), -1)
    return flattened @ fc_w.astype(np.int64).T + fc_bias.astype(np.int64)


def write_mem(path: Path, values: np.ndarray, width: int) -> None:
    mask = (1 << (width * 4)) - 1
    lines = [f"{int(value) & mask:0{width}x}" for value in values.reshape(-1)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("fpga_artifacts/folded_fp32.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("fpga_artifacts"))
    parser.add_argument("--patch-count", type=int, default=None)
    args = parser.parse_args()
    if args.patch_count is not None and args.patch_count < 1:
        parser.error("--patch-count must be positive")

    conv_w_fp, conv_b_fp, fc_w_fp, fc_b_fp = load_weights(args.weights)
    x_calibration = load_data(args.data_dir, "train")
    x_test = load_data(args.data_dir, "test")
    y_test_path = args.data_dir / "y_test.npy"
    if not y_test_path.is_file():
        raise FileNotFoundError(f"Missing {y_test_path}")
    y_test = np.load(y_test_path).astype(np.int64)
    if y_test.shape != (len(x_test),) or not np.isin(y_test, [0, 1]).all():
        raise ValueError("y_test.npy must contain one class label (0 or 1) per test image.")
    if args.patch_count is not None:
        x_test, y_test = x_test[:args.patch_count], y_test[:args.patch_count]
    if len(x_test) == 0:
        raise ValueError("No test patches selected.")

    q_conv_w, conv_w_scale = quantize_weights(conv_w_fp)
    conv_bias_scale = INPUT_SCALE * conv_w_scale
    q_conv_b = quantize_bias(conv_b_fp, conv_bias_scale, "Convolution bias")

    calibration_acc = conv_accumulator(
        x_calibration, q_conv_w.astype(np.int64), q_conv_b.astype(np.int64)
    )
    calibration_real = np.maximum(
        calibration_acc * conv_bias_scale, 0.0
    )
    maximum_activation = float(np.max(calibration_real))
    if maximum_activation <= 0.0:
        raise ValueError("Calibration produced no positive convolution activations.")
    activation_scale = maximum_activation / 127.0

    q_fc_w, fc_w_scale = quantize_weights(fc_w_fp)
    fc_bias_scale = activation_scale * fc_w_scale
    q_fc_b = quantize_bias(fc_b_fp, fc_bias_scale, "Fully connected bias")

    logits = quantized_forward(
        x_test, q_conv_w, q_conv_b, q_fc_w,
        conv_w_scale, activation_scale, fc_w_scale, q_fc_b,
    )
    predictions = logits.argmax(axis=1)
    accuracy = float(np.mean(predictions == y_test) * 100.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_mem(args.output_dir / "conv_weights.mem", q_conv_w, 2)
    write_mem(args.output_dir / "conv_bias.mem", q_conv_b, 8)
    write_mem(args.output_dir / "fc_weights.mem", q_fc_w, 2)
    write_mem(args.output_dir / "fc_bias.mem", q_fc_b, 8)
    write_mem(args.output_dir / "test_patches.mem", x_test.astype(np.int8), 2)
    reference_lines = [
        "# sample_index predicted_class logit_clean logit_dusty expected_class"
    ]
    reference_lines.extend(
        f"{i} {CLASS_NAMES[int(predictions[i])]} "
        f"{int(logits[i, 0])} {int(logits[i, 1])} {CLASS_NAMES[int(y_test[i])]}"
        for i in range(len(y_test))
    )
    (args.output_dir / "expected_out.txt").write_text(
        "\n".join(reference_lines) + "\n", encoding="ascii"
    )
    metadata = {
        "format": "signed two's-complement hex, one value per line",
        "input_shape": [3, 28, 28],
        "input_scale": INPUT_SCALE,
        "conv_weight_scale": conv_w_scale,
        "conv_bias_scale": conv_bias_scale,
        "activation_scale": activation_scale,
        "fc_weight_scale": fc_w_scale,
        "fc_bias_scale": fc_bias_scale,
        "conv_weights_shape": list(q_conv_w.shape),
        "fc_weights_shape": list(q_fc_w.shape),
        "test_patch_count": len(x_test),
        "int8_test_accuracy_percent": accuracy,
        "classes": {"0": "Clean", "1": "Dusty"},
    }
    (args.output_dir / "quantization.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"INT8 test accuracy: {accuracy:.2f}% ({len(y_test)} patches)")
    print(f"Exported FPGA reference files to {args.output_dir}")


if __name__ == "__main__":
    main()
