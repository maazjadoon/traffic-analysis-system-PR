# OmniTraffic Studio - AI Highway Traffic Analysis System

OmniTraffic Studio is a production-grade, local, real-time AI-powered Traffic Analysis System optimized for low-GPU environments (RTX 3050 6GB equivalent) and custom-tailored for the unique, heterogeneous traffic conditions of Pakistani and Indian highways. It handles non-lane-disciplined flows, dense overlapping vehicles, low-light night visual inputs, and multi-segment tracking.

---

## 1. System Architecture Blueprint

```
                              +-------------------------------------------+
                              |              Nginx Reverse Proxy          |
                              +------+-----------------------------+------+
                                     |                             |
                       HTTP / static |                       REST  | /api
                                     v                             v
                       +-------------+-------------+  +------------+-------------+
                       |       React Frontend      |  |       FastAPI Backend     |
                       |    (Konva / Recharts)     |  |          (Uvicorn)        |
                       +---------------------------+  +-----+---------------+-----+
                                                            |               |
                                              Read / Write  |               | Queue Tasks
                                                            v               v
                                                     +------+------+  +-----+-----+
                                                     | PostgreSQL  |  |   Redis   |
                                                     +-------------+  +-----+-----+
                                                                            |
                                                                            | Pick Up Tasks
                                                                            v
                                                                      +-----+-----+
                                                                      |  Celery   |
                                                                      |  Worker   |
                                                                      | (YOLO/Byte|
                                                                      |  Tracker) |
                                                                      +-----------+
```

---

## 2. Directory Structure Tree

The system is fully modularized and contains the following file structures:

```
traffic-analysis-system/
├── backend/
│   ├── app/
│   │   ├── api/routes/
│   │   │   └── analytics.py  # 8 REST endpoints with Pydantic schemas
│   │   ├── core/
│   │   │   ├── config.py         # App configurations
│   │   │   └── database.py       # Async SQLAlchemy engine & base
│   │   ├── models/
│   │   │   └── models.py         # Declarative SQL models (PostgreSQL compatible)
│   │   ├── schemas/
│   │   │   └── schemas.py        # Pydantic validation serializers
│   │   └── ai/
│   │       ├── pipeline.py       # YOLOv8 + ByteTrack frame execution loop
│   │       ├── tracker.py        # Supervision ByteTrack integration
│   │       ├── line_cross.py     # Precise Vector Cross-Product math library
│   │       └── preprocess.py     # Low-light brightness detection & CLAHE
│   ├── celery_worker.py          # Asynchronous worker task runner
│   ├── requirements.txt          # Python dependencies
│   └── Dockerfile                # Backend containerization template
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── VideoUpload/
│   │   │   │   └── VideoUpload.jsx
│   │   │   ├── PathDrawer/
│   │   │   │   └── PathDrawer.jsx  # Interactive Konva.js drawing canvas
│   │   │   └── Dashboard/
│   │   │       └── Dashboard.jsx   # Analytics charts and metrics card
│   │   ├── services/
│   │   │   └── api.js            # HTTP Axios client setup
│   │   ├── App.jsx               # Application coordinator
│   │   ├── index.css             # Vanilla CSS design stylesheet
│   │   └── main.jsx
│   ├── package.json
│   ├── index.html
│   └── Dockerfile
├── nginx/
│   └── nginx.conf                # Unified reverse proxy router configuration
├── docker-compose.yml            # Services orchestration configuration
├── schema.sql                    # Pure PostgreSQL DDL SQL file
└── README.md                     # Setup guide and training instructions
```

---

## 3. Step-by-Step Setup & Deployment Guide

Follow these instructions to launch the stack locally or on a production node:

### Pre-requisites
1. **Docker Engine & Compose:** Ensure Docker is running.
2. **NVIDIA Container Toolkit (Optional but Recommended):** Required for graphics acceleration inside Docker containers on NVIDIA GPUs.
3. **Download pre-trained weights (Automatically handled on start):** The backend downloads `yolov8s.pt` dynamically on startup, or you can place your custom weights directly inside `backend/yolov8s.pt`.

### Launching the Stack

You can launch the stack in either **CPU-only mode** (highly compatible, runs on all systems including macOS/Windows/Linux) or **NVIDIA GPU-accelerated mode** (for maximum AI processing speed on systems with NVIDIA graphics cards).

#### Option A: CPU-Only Mode (Universal Default)
Perfect for testing, development, and non-GPU machines.
1. Spin up the containers using the default Docker Compose configuration:
   ```bash
   docker compose up --build -d
   ```

#### Option B: NVIDIA GPU-Accelerated Mode (Recommended for Production)
Requires an NVIDIA GPU, NVIDIA drivers, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed.
1. Spin up the containers using both the base configuration and the GPU overlay file:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
   ```

### Verifying and Accessing the Stack
1. Verify all service containers are active:
   ```bash
   docker compose ps
   ```
   *Note: On startup, the `backend` container automatically checks database connectivity and runs startup bootstrapping scripts to compile the relational SQL tables inside PostgreSQL.*

4. Access the client interface:
   - **Frontend App:** Open your browser and navigate to `http://localhost`.
   - **Interactive API Documentation:** Open `http://localhost/docs` to view Swagger specs for all 8 REST endpoints.

---

## 4. Custom YOLO Training Instructions (Local Vehicles)

To capture localized highway vehicle classes (e.g., Rickshaws, Chingchi auto-rickshaws, Qingqi motorcycle trolleys, loading carts, agricultural tractors, localized trucks, and busses) with high accuracy, follow this pipeline to fine-tune a custom YOLOv8 model targeting **mAP50 $\ge$ 0.75**.

### Step 4.1: Dataset Acquisition & Labeling
1. **Roboflow Universe:** Search Roboflow for "Pakistani traffic" or "Indian highway" datasets. Alternatively, capture frame screenshots from elevated overhead CCTV camera feeds on regional highway sections.
2. **Annotation classes:** Annotate bounding boxes using Roboflow or CVAT with the following target tags:
   - `car` (sedans, hatchbacks)
   - `motorcycle` (motorbikes)
   - `rickshaw` (auto-rickshaws, Qingqi)
   - `truck` (heavy cargo containers, local decorated trucks)
   - `bus` (local coaches)
   - `tractor` (agricultural trolleys)
3. **Format Export:** Export dataset in **YOLOv8** format. This generates a `data.yaml` pointing to split paths:
   ```yaml
   train: ../train/images
   val: ../val/images
   test: ../test/images

   nc: 6
   names: ['car', 'motorcycle', 'rickshaw', 'truck', 'bus', 'tractor']
   ```

### Step 4.2: Execution Training Command
We recommend using **YOLOv8s** (small) as the ideal trade-off between VRAM budget limits (6GB target) and fine accuracy details. Execute training in your local Python environment equipped with CUDA:

```python
from ultralytics import YOLO

# 1. Load pre-trained base model weights
model = YOLO('yolov8s.pt')

# 2. Run fine-tuning training loop
results = model.train(
    data='path/to/data.yaml',
    epochs=100,                  # Target epochs for stable weights convergence
    imgsz=640,                   # Image input dimensions (matches pipeline prep resize)
    batch=16,                    # Safe VRAM size to avoid GPU memory OOMs
    device=0,                    # Target CUDA graphics card ID
    workers=8,                   # Multithreading loader stride
    lr0=0.01,                    # Initial learning rate
    cos_lr=True,                 # Cosine learning rate scheduler
    close_mosaic=10,             # Deactivate mosaic augmentation in final 10 epochs
    val=True                     # Validate mAP performance after every epoch
)
```

### Step 4.3: Target Metric Benchmarks
Ensure the model meets or exceeds the following metrics in validation reports before exporting:
- **mAP50 (All Classes):** $\ge$ 0.75 (rickshaws and bikes may require extensive overlap annotations).
- **mAP50-95:** $\ge$ 0.50.
- **Precision:** $\ge$ 0.80.
- **Recall:** $\ge$ 0.72.

### Step 4.4: Exporting Custom Weights
Once validation benchmarks are met, compile the weights for deployment:
```python
model.export(format='engine', half=True)  # Compiles high-speed TensorRT on local hardware
```
Rename the output weights file to `yolov8s.pt` (or customize the `YOLO_MODEL` setting in `docker-compose.yml`) and replace the default file inside `/backend` to automatically utilize your optimized custom weights!
