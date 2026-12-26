# 🫁 X-Ray Analyzer

Multi-label detection of lung diseases on chest X-rays, trained on the [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) dataset. A convolutional neural network (PyTorch) learns image features, and one **XGBoost** classifier per label produces the final probabilities. The project exposes a REST API (FastAPI) and a simple web interface (Streamlit). Educational project (Deep Learning Basics), **not a diagnostic tool**.

## Table of contents

- [How it works](#how-it-works)
- [Project architecture](#project-architecture)
- [Requirements](#requirements)
- [Data (MIMIC-CXR-JPG)](#data-mimic-cxr-jpg)
- [Processing images with PySpark](#processing-images-with-pyspark)
- [Configuration (.env)](#configuration-env)
- [Running the app with ready models](#running-the-app-with-ready-models)
- [Running locally (without Docker)](#running-locally-without-docker)
- [Running with Docker Compose](#running-with-docker-compose)
- [Training and logging](#training-and-logging)
- [Using the API](#using-the-api)
- [Tests](#tests)
- [Repository structure](#repository-structure)
- [Notes](#notes)

## How it works

1. **Data**: MIMIC-CXR-JPG 2.1.0 tables (`split`, `metadata`, `chexpert`) are joined into one table. Only frontal views (AP/PA) are kept, and the official patient-level train/validate/test split is used, so no patient appears in two splits (`DataLoader/Loader.py`).
2. **Labels**: 11 CheXpert labels (Atelectasis, Consolidation, Edema, Lung Lesion, Lung Opacity, No Finding, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax, Support Devices). Uncertain (-1) and missing labels are mapped to 0 (`UNCERTAIN_AS`, `MISSING_AS` in `config/config.py`). Images with a label from `DROP_LABELS` are removed together with those columns.
3. **Preprocessing**: each image is converted to grayscale, enhanced with CLAHE and resized to `224x224` (`DataLoader/preprocess.py`, shared by the Spark job, training and the API). Images are loaded lazily by a PyTorch `Dataset` (`DataLoader/XrayDataset.py`), either from the original JPG files or from `images.npy` prepared by PySpark (`DataLoader/ImageStore.py`).
4. **CNN** (`agent/XrayAgent.py`): convolutional feature extractor followed by adaptive average pooling and a linear head with one logit per label. Trained with `BCEWithLogitsLoss` and a per-label `pos_weight` to compensate for class imbalance. Early stopping on validation loss; the best model and the last checkpoint are saved.
5. **XGBoost** (`agent/XGBoostAgent.py`): the pooled CNN features are fed into one `XGBClassifier` per label. Labels with only one class in the training set are skipped.
6. **API** (`server/api.py`, `server/server.py`): accepts images and returns the probability of every label plus a summary.
7. **Frontend** (`frontend/`): Streamlit app for uploading images and viewing the result.

## Project architecture

```
Streamlit (frontend) ──HTTP──▶ FastAPI (server/api.py) ──▶ XrayAgent (CNN features) ──▶ XGBoostAgent ──▶ result
                                                                    ▲
                                                                    │
                                            train/train.py (training) · train/sanity_check.py

PhysioNet bucket (JPG) ──▶ PySpark (tools/spark_preprocess.py) ──▶ tools/build_npy.py ──▶ images.npy ──▶ training
```

## Requirements

- Python 3.12 **or** Docker + Docker Compose
- Access to MIMIC-CXR-JPG (credentialed PhysioNet account and signed data use agreement)
- A GPU is optional: the code uses CUDA when available and falls back to CPU otherwise
- Docker for processing images with PySpark (Java and Spark are inside the image from `Dockerfile.spark`)
- For downloading images: the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) (`gcloud`) and a Google Cloud project with billing enabled (the bucket is *requester pays*; a small sample costs very little)

## Data (MIMIC-CXR-JPG)

> **The data is licensed. Never commit images or tables to the repository** (they are in `.gitignore`) and do not share them.

1. **Tables.** Download `mimic-cxr-2.0.0-split.csv.gz`, `mimic-cxr-2.0.0-metadata.csv.gz` and `mimic-cxr-2.0.0-chexpert.csv.gz` from PhysioNet into one folder and set `META_DIR` to it.
2. **Images.** The images live in the PhysioNet requester-pays bucket `gs://mimic-cxr-jpg-2.1.0.physionet.org`. To fetch only the images used by a small experiment:

   ```bash
   gcloud auth login
   gcloud config set project <your-project-id>
   python -m tools.download_sample
   ```

   The script uses `META_DIR`, `IMAGE_DIR`, `BILLING_PROJECT` and `MAX_TRAIN_ROWS` (> 0) from `.env` and downloads exactly the images that `split_data()` selects (train rows plus `MAX_TRAIN_ROWS // 5` validation and test rows). Files that are already present are skipped, so it can be re-run safely. Keep `IMAGE_DIR` outside the repository.

This is enough for a small experiment. For more images use PySpark (next section), which does not store the original files on your disk.

## Processing images with PySpark

The whole dataset is about 570 GB, but the network only needs small images. The Spark job reads the original JPG files directly from the bucket, applies the preprocessing once and saves only the result. Labels are not stored there, so changing `UNCERTAIN_AS` or the model does not require another run. Changing `IMG_SIZE` or the CLAHE parameters does.

Run in PowerShell, in the project folder (replace the paths and the project id):

1. Build the image (once) and log in with the Google account linked to PhysioNet:

   ```powershell
   docker build -f Dockerfile.spark -t xray-spark .
   gcloud auth application-default login
   ```

2. Save the list of images selected by the current configuration (`MAX_TRAIN_ROWS`):

   ```powershell
   python -m tools.export_index C:/Users/me/xray_processed/index.parquet
   ```

3. Run Spark (one line). It ends with `DONE: N of N images, 0 failed`:

   ```powershell
   docker run --rm -v "${PWD}:/app" -v "$env:APPDATA/gcloud:/root/.config/gcloud:ro" -v "C:/Users/me/xray_processed:/data/processed" xray-spark python -m tools.spark_preprocess --index /data/processed/index.parquet --input gs://mimic-cxr-jpg-2.1.0.physionet.org --output /data/processed/images --project your-gcp-project-id
   ```

4. Merge the result into `images.npy`:

   ```powershell
   python -m tools.build_npy C:/Users/me/xray_processed
   ```

5. Set `PROCESSED_DIR` in `.env` to the same folder. The training log should then show `Images: ...images.npy`.

| Option                       | Description                                                                    |
|------------------------------|--------------------------------------------------------------------------------|
| `--size`                     | Image size, `224` by default. Must be equal to `IMG_SIZE` in `config/config.py` |
| `--limit`                    | Process only the first N images (cheap test before the full run)               |
| `--threads`, `--partitions`  | Parallelism (about 400 partitions for the whole dataset)                       |
| `--memory`                   | Spark memory, e.g. `16g`                                                       |

Process the whole dataset on a virtual machine in Google Cloud (US region, close to the bucket) with the same image and job. **Delete the machine afterwards**: it is billed as long as it exists. `images.npy` is still licensed data, so do not share it.

## Configuration (.env)

Configuration is read from environment variables via `python-dotenv` (`config/config.py`). Create a `.env` file in the project root:

```env
# Folder with the three MIMIC-CXR .csv.gz tables
META_DIR=C:\Users\me\data\mimic_meta
# Folder where images are stored (same layout as in the bucket: files/p10/p10000032/...)
IMAGE_DIR=C:\Users\me\xray_images
# Folder with images.npy made by PySpark. Empty = train on the original JPG files
PROCESSED_DIR=

# Image download (tools/download_sample.py)
BUCKET=gs://mimic-cxr-jpg-2.1.0.physionet.org
BILLING_PROJECT=your-gcp-project-id

# 0 = whole dataset; N = N training rows (validation/test = N // 5). Start small, e.g. 100
MAX_TRAIN_ROWS=100
# Upper limit of epochs (early stopping usually stops earlier)
EPOCHS=5
# DataLoader workers (set 0 on Windows if you see multiprocessing errors)
NUM_WORKERS=2
# Last training checkpoint (not saved if this is missing)
PATH_CKPT=Model_CNN/checkpoint_last.pt

# Address the Streamlit frontend uses to reach the API
BACKEND_URL=http://localhost:5000/
```

Do not wrap Windows paths in quotes. Other parameters (image size, channel sizes, labels, paths of saved models) are in `config/config.py`.

## Running the app with ready models

To start only the API and the frontend you need no data, no `.env` and no training, just two model files from the same training run:

```
Model_CNN/xray_cnn_model.pth
Model_XGB/xgb_model.joblib
```

Create both folders in the project root (they are not in the repository), copy the files, install the dependencies (step 1 below) and go straight to step 6. After a change of the CNN architecture old model files no longer load.

## Running locally (without Docker)

1. Create a virtual environment and install dependencies. For a GPU, install the CUDA build of PyTorch first (see [pytorch.org](https://pytorch.org/get-started/locally/)).

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Prepare the data and `.env` (see above).
3. **Sanity check**: the network must be able to overfit a single batch. It writes `sanity_check.log`.

   ```bash
   python -m train.sanity_check
   ```

4. Train (writes models to `Model_CNN/` and `Model_XGB/`, logs to `History/`):

   ```bash
   python -m train.train
   ```

5. Look at the curves:

   ```bash
   tensorboard --logdir History/tb
   ```

6. Start the API and, in a second terminal, the frontend:

   ```bash
   python -m uvicorn server.api:app --host 0.0.0.0 --port 5000
   python -m streamlit run frontend/main_front.py
   ```

   Open `http://localhost:8501` and upload a chest X-ray.

## Running with Docker Compose

Docker needs access to the data, so `docker-compose.yml` mounts `META_DIR` and `IMAGE_DIR` from `.env` (read-only) into the `train` container as `/data/meta` and `/data/images`. Leave `PROCESSED_DIR` empty here: the containers read the original JPG files.

```bash
docker compose down -v          # remove old model volumes (otherwise training is skipped)
docker compose up --build
```

| Service       | Description                                                                          | Port   |
|---------------|--------------------------------------------------------------------------------------|--------|
| `train`       | Trains the CNN and XGBoost if the models do not exist yet in the volumes             | none   |
| `api`         | FastAPI server with the prediction endpoint (starts after `train` finishes)          | `5000` |
| `frontend`    | Streamlit interface                                                                  | `8501` |
| `tensorboard` | TensorBoard with the training logs                                                   | `6006` |

Models and history are stored in named volumes (`models_cnn`, `models_xgb`, `history`), so a repeated `docker compose up` does not retrain. Use `docker compose down -v` to start over. Training in Docker runs on CPU; train on the GPU locally for larger experiments.

## Training and logging

`train/train.py`:

1. Builds the dataset and splits it (`DataLoader.split_data`, optionally limited by `MAX_TRAIN_ROWS`).
2. Counts positives per label and computes `pos_weight`.
3. Trains the CNN with validation after every epoch and early stopping.
4. Evaluates the best model on the test set (macro AUROC and F1, per-label AUROC).
5. Trains and evaluates one XGBoost model per label on the CNN features.

What is logged:

| What                                   | Where                                                         |
|----------------------------------------|---------------------------------------------------------------|
| Plain-text training log                | `History/train.log`                                           |
| Sanity check log                       | `sanity_check.log`                                            |
| Train and validation curves (loss, macro AUROC, macro F1, per-label validation AUROC) | TensorBoard, `History/tb/` |
| Hyperparameters and final metrics (`val_loss`, `val_auroc`, `best_epoch`) | TensorBoard, tab *HPARAMS*    |
| History and test results of each run  | `History/history_<timestamp>.json`, `History/results_agent_<timestamp>.json` |
| Best model and last checkpoint         | `Model_CNN/xray_cnn_model.pth`, `Model_CNN/checkpoint_last.pt` |

## Using the API

### `POST /make_predict`

Accepts one or more image files (`multipart/form-data`, field `files`) and returns one prediction per image.

```bash
curl -X POST "http://localhost:5000/make_predict" \
  -F "files=@path/to/image1.jpg" \
  -F "files=@path/to/image2.jpg"
```

Example response (shortened):

```json
[
  {
    "is_healthy": false,
    "findings": {
      "Atelectasis": 0.12,
      "Edema": 0.71,
      "No Finding": 0.08,
      "Pleural Effusion": 0.64
    },
    "top_finding": "Edema",
    "confidence": 0.71
  }
]
```

- `findings`: probability of every label.
- `is_healthy`: `true` when the probability of "No Finding" is at least 0.5.
- `top_finding`: the most probable label other than "No Finding" and "Support Devices".
- `confidence`: probability of `top_finding` (or of "No Finding" for a healthy image).

If the models have not been trained or loaded, the API returns `503 Model is not available`. Models are loaded at startup, so restart the API after adding them.

## Tests

The `test/` directory contains unit and integration tests (API, data loader, CNN and XGBoost agents, training, sanity check, image downloader, processed images). They run on small synthetic MIMIC-like data and do not need the real dataset or a GPU:

```bash
python -m pytest test -q
```

## Repository structure

```
Xray_Analyzer/
├── agent/              # CNN (XrayAgent) and XGBoost classifier (XGBoostAgent)
├── config/             # Configuration (environment variables, hyperparameters, labels)
├── DataLoader/         # MIMIC-CXR tables, preprocessing, PyTorch dataset (XrayDataset), Spark output (ImageStore)
├── frontend/           # Streamlit user interface
├── server/             # FastAPI API
├── tools/              # Image sample download, Spark job, building images.npy
├── train/              # train.py (training) and sanity_check.py (overfit one batch)
├── test/               # Tests (pytest)
├── docker-compose.yml  # Services: train / api / frontend / tensorboard
├── Dockerfile          # Base image for all services
├── Dockerfile.spark    # Image for the PySpark job
└── requirements.txt    # Python dependencies
```

## Notes

- The CNN is both a feature extractor and a base classifier: it is trained end to end, and its pooled features feed XGBoost.
- Class imbalance is handled with per-label `pos_weight` in the loss.
- Images uploaded through the API are processed the same way as training data (`DataLoader/preprocess.py`) to keep preprocessing consistent.
- MIMIC-CXR-JPG data must stay outside the repository and may be used only under the PhysioNet data use agreement.