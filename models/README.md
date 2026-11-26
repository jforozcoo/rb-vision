# models/

Model files are not versioned. Regenerate them from the repository root:

```bash
yolo export model=yolo11n.pt format=ncnn imgsz=640
```

Then move the outputs here (`yolo11n.pt`, `yolo11n_ncnn_model/`, ...).
LiteRT variants (FP32, dynamic INT8, static INT8) go here as well.
