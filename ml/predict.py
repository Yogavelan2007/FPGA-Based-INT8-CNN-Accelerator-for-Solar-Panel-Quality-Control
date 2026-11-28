import sys
import cv2
import numpy as np

# 1. Load INT8 weights and biases from fpga_artifacts
conv_w = np.array([int(x, 16) for x in open("fpga_artifacts/conv_weights.mem")], dtype=np.uint8).view(np.int8)
conv_b = np.array([int(x, 16) for x in open("fpga_artifacts/conv_bias.mem")], dtype=np.uint32).view(np.int32)
fc_w   = np.array([int(x, 16) for x in open("fpga_artifacts/fc_weights.mem")], dtype=np.uint8).view(np.int8)
fc_b   = np.array([int(x, 16) for x in open("fpga_artifacts/fc_bias.mem")], dtype=np.uint32).view(np.int32)

num_filters = len(conv_b)
conv_w = conv_w.reshape(num_filters, 27).astype(np.int32)
fc_w   = fc_w.reshape(2, -1).astype(np.int32)

# Auto-detect 40x40 (972 features) vs 28x28 (288 features)
in_size = 40 if fc_w.shape[1] == num_filters * 81 else 28

# 2. Read and preprocess your image
img_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
img = cv2.imread(img_path, cv2.IMREAD_COLOR)
if img is None:
    print(f"Error: '{img_path}' image kidaikala! Path check pannunga.")
    sys.exit(1)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
resized = cv2.resize(img_rgb, (in_size, in_size), interpolation=cv2.INTER_AREA)
chw = np.transpose(resized >> 1, (2, 0, 1))

# 3. Run INT8 CNN (Conv -> ReLU -> Shift -> MaxPool -> Dense)
patches = np.array(
    [chw[:, r:r+3, c:c+3].reshape(-1) for r in range(0, in_size - 2, 2) for c in range(0, in_size - 2, 2)],
    dtype=np.int32,
)
conv_out = np.clip(np.maximum((patches @ conv_w.T) + conv_b, 0) >> 7, 0, 127)

conv_h = (in_size - 3) // 2 + 1
fmap = conv_out.reshape(conv_h, conv_h, num_filters)
pool_h = conv_h // 2
pooled = np.array(
    [[np.max(fmap[2*r:2*r+2, 2*c:2*c+2], axis=(0, 1)) for c in range(pool_h)] for r in range(pool_h)],
    dtype=np.int32,
)

flat_feat = np.transpose(pooled, (2, 0, 1)).reshape(-1)
logits = (fc_w @ flat_feat) + fc_b
pred = int(np.argmax(logits))

print(f"\nImage  : {img_path}")
print(f"Scores -> Clean: {logits[0]} | Dusty: {logits[1]}")
print("Result :", "DUSTY SOLAR PANEL" if pred == 1 else "CLEAN SOLAR PANEL")