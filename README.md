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

## Cell-phone detector (fine-tuning and distillation)

YOLO11n specialized to a single class, cell phone, by fine-tuning it on
COCO images with phones, with and without a YOLO11m teacher (knowledge
distillation). Results on the Raspberry Pi, static INT8, 320×320 input,
514 test images with 262 phones:

| Model | mAP50 | mAP50-95 | Inference |
|---|---|---|---|
| YOLO11n, general | 0.347 | 0.237 | 46.0 ms |
| Phone-only, fine-tuned | 0.469 | 0.296 | 45.7 ms |
| Phone-only, distilled from YOLO11m | 0.443 | 0.291 | 45.9 ms |

Demo: https://www.youtube.com/watch?v=lT1G8OpRVCQ

### Train (PC with a CUDA GPU)

Training uses a separate environment with GPU PyTorch and `ultralytics==8.4.219`.
Build the data (downloads COCO val2017 and the ~4,800 train2017 images with a
phone, about 1.8 GB). Training, hold-out, test and calibration images are
disjoint, and none come from COCO128:

```bash
python src/make_trainset.py
python src/make_phoneset.py
```

Train with phone labels only (`classes=67`), once without and once with the teacher:

```bash
yolo train model=models/yolo11n.pt data=data/phone.yaml classes=67 imgsz=320 epochs=20 batch=16 \
  optimizer=AdamW lr0=0.0001 warmup_epochs=0 seed=0 project=runs/kd name=phone-finetune
yolo train model=models/yolo11n.pt data=data/phone.yaml classes=67 imgsz=320 epochs=20 batch=16 \
  optimizer=AdamW lr0=0.0001 warmup_epochs=0 seed=0 project=runs/kd name=phone-distill distill_model=yolo11m.pt
```

Copy each `weights/best.pt` (under `runs/detect/runs/kd/<name>/`) to
`models/yolo11n_phone.pt` and `models/yolo11n_phone_distill.pt`.

### Export (PC, `.venv-export`)

Static INT8, calibrated on 100 phone images from the training split:

```bash
yolo export model=models/yolo11n_phone.pt format=litert imgsz=320 quantize=8 data=data/phone-calib.yaml
yolo export model=models/yolo11n_phone_distill.pt format=litert imgsz=320 quantize=8 data=data/phone-calib.yaml
```

### Measure (Raspberry Pi)

Copy the `.tflite` files, `data/phone-test.yaml`, and the test images and labels
listed in `datasets/coco/rbv-phone-test.txt` (keeping the `datasets/coco/` layout). Then:

```bash
yolo val model=models/yolo11n_phone_int8.tflite data=data/phone-test.yaml classes=67 imgsz=320 batch=1
python src/live_detect.py --model models/yolo11n_phone_int8.tflite --imgsz 320 --no-show --stream 8000 --max-frames 500
```
