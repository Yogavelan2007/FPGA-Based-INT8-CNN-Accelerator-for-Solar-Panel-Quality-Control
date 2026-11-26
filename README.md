# Solar Panel Dust Detection FPGA CNN

Binary image classification of solar panels as **Clean (class 0)** or
**Dusty (class 1)**. The reported project result is **87% accuracy**. The
currently available notebook log records 85.96% FP32 validation accuracy and
91.38% FP32 test accuracy; the generated INT8 reference currently measures
91.38% on the 58-image test split. Treat the scores as split-specific results,
not as a guarantee for other datasets.

## Pipeline

1. Prepare 28x28 RGB images from the Kaggle Solar Panel Images dataset (or a
   local dataset containing sibling `Clean/` and `Dusty/` folders).
2. Train the CNN, select weights by validation accuracy, and fold batch
   normalization into the convolution layer.
3. Calibrate and quantize folded weights to signed INT8. Export the memory
   images, test input patches, quantization scales, and expected predictions.

```powershell
python -m pip install -r requirements.txt
python ml/prepare_data.py
python ml/train_cnn.py
python ml/quantize_ref.py
```

For a local dataset, use
`python ml/prepare_data.py --dataset-root path\to\dataset`.
Training accepts `--epochs`, `--data-dir`, and `--output-dir`; quantization
accepts `--weights`, `--patch-count`, and the corresponding data/output paths.

## FPGA reference files

`fpga_artifacts/` contains the generated files:

- `conv_weights.mem`, `fc_weights.mem`: signed INT8 weights, one byte per
  line as two-digit hexadecimal two's-complement values.
- `conv_bias.mem`, `fc_bias.mem`: signed INT32 biases, one word per line as
  eight-digit hexadecimal two's-complement values.
- `test_patches.mem`: test images in NCHW order, one signed INT8 pixel byte
  per line.
- `expected_out.txt`: per-patch predicted class, integer reference logits,
  and ground-truth class.
- `quantization.json`: tensor shapes, scales, test count, and measured INT8
  accuracy.

The integer reference uses input scale 1/128, calibrated post-ReLU
convolution activations, 2x2 max pooling, and integer fully connected
accumulators. `expected_out.txt` is a readable report, not a `$readmemh`
image.

Run `python ml/quantize_ref.py` to regenerate the reference files and print
the measured INT8 test accuracy. Training outputs `folded_fp32.npz` and
`training_metrics.json`; these and the prepared dataset are generated files
and are intentionally excluded from Git.

## Folder structure

```text
ml/
  prepare_data.py
  train_cnn.py
  quantize_ref.py
data/                       # generated splits; ignored
fpga_artifacts/             # exported reference files
README.md
requirements.txt
.gitignore
Untitled-1.ipynb            # original experiment and recorded metrics
```
