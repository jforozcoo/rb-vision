# rb-vision

Demo of real-time object detection on a Raspberry Pi 4B with a USB camera,
using a lightweight YOLO model (YOLO11n) and comparing floating-point and
quantized versions of it in terms of speed, size, and accuracy.

## Results (Raspberry Pi 4B, LiteRT, 320×320 input)

| Model | Size | Inference | FPS | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| FP32 | 10.19 MB | 95.0 ms | 9.57 | 0.457 | 0.284 |
| Dynamic INT8 (w8a32) | 2.83 MB | 86.8 ms | 10.38 | 0.456 | 0.276 |
| Static INT8 | 3.02 MB | 46.4 ms | 18.20 | 0.435 | 0.274 |

## Layout

```
src/live_detect.py   real-time detection from a camera, with latency/CPU/RAM stats
src/mjpeg_stream.py  browser viewer (video + stats), runs in its own process
src/make_subsets.py  builds the validation and calibration image sets
data/                dataset YAMLs written by make_subsets.py
models/              model files (not versioned)
```

## Reproduce

All commands run from the repository root. Datasets are stored in
`datasets/`; point Ultralytics there once on each machine:

```bash
yolo settings datasets_dir=$PWD/datasets
```

### 1. Export the models (PC)

Export runs on a Linux x86_64 PC, in its own virtual environment:

```bash
python3 -m venv .venv-export && source .venv-export/bin/activate
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-export.txt
```

Build the image sets from COCO128: 23 validation images (5–10 per class) and
64 calibration images, never shared:

```bash
python src/make_subsets.py --classes person bottle cup "teddy bear" chair
```

Download YOLO11n and export the three variants to `models/`:

```bash
wget -P models https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
yolo export model=models/yolo11n.pt format=litert imgsz=320                                # FP32
yolo export model=models/yolo11n.pt format=litert imgsz=320 quantize=w8a32                 # dynamic INT8
yolo export model=models/yolo11n.pt format=litert imgsz=320 quantize=8 data=data/calib.yaml  # static INT8
```

### 2. Set up the Raspberry Pi

Raspberry Pi OS 64-bit. `/tmp` is small on the Pi, so pip gets another
temporary folder:

```bash
python3 -m venv .venv && source .venv/bin/activate
mkdir -p ~/tmp
TMPDIR=~/tmp pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
TMPDIR=~/tmp pip install -r requirements.txt
```

Copy the models and the validation set from the PC:

```bash
scp models/*.tflite <user>@<pi-address>:~/rb-vision/models/
scp -r data datasets/rbv-val <user>@<pi-address>:~/rb-vision/   # then move rbv-val into datasets/
```

### 3. Measure (Raspberry Pi)

Accuracy, for each model:

```bash
yolo val model=models/yolo11n.tflite data=data/val.yaml imgsz=320 batch=1
```

Latency, CPU and RAM with the live camera, for each model. The viewer is at
`http://<pi-address>:8000/` and a summary is printed at the end:

```bash
python src/live_detect.py --model models/yolo11n.tflite --imgsz 320 --no-show --stream 8000 --max-frames 500
```

Repeat both with `models/yolo11n_w8a32.tflite` and `models/yolo11n_int8.tflite`.
