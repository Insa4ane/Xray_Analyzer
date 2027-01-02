import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
API_KEY = os.getenv("API_KEY")
META_DIR = os.getenv("META_DIR")
IMAGE_DIR = os.getenv("IMAGE_DIR") #cannot in the project !!!!
IMG_SIZE = 224
INPUT_CHANNELS = 1
CHANNEL_SIZES = [64,128,256,512] # for resnet-18
#EPOCHS = 100
EPOCHS=int(os.getenv("EPOCHS", "100"))
BATCH_SIZE = 32
PATH_MODEL="Model_CNN/xray_cnn_model.pth"
PATH_XGB="Model_XGB/xgb_model.joblib"
PATH_HISTORY="History/"
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000/")
CHECXPERT_FILE='mimic-cxr-2.0.0-chexpert.csv.gz'
SPLIT_FILE='mimic-cxr-2.0.0-split.csv.gz'
META_FILE='mimic-cxr-2.0.0-metadata.csv.gz'
DROP_LABELS = ["Fracture", "Cardiomegaly", "Enlarged Cardiomediastinum"]

LABELS = [
    "Atelectasis", "Consolidation", "Edema", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]

ID_COLUMNS = ["path", "dicom_id", "study_id", "subject_id", "split", "ViewPosition"]
UNCERTAIN_AS = 0.0
MISSING_AS = 0.0
NUM_LABELS = len(LABELS)
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "2"))
PATH_CKPT =os.getenv("PATH_CKPT")

SEED = 42
MAX_TRAIN_ROWS = int(os.getenv("MAX_TRAIN_ROWS", "0"))  # 0 = cały zbiór; N = N wierszy treningowych (val/test = N // 5)
BUCKET = os.getenv("BUCKET")
BILLING_PROJECT = os.getenv("BILLING_PROJECT")  # projekt GCP rozliczany za bucket typu requester-pays

PROCESSED_DIR = os.getenv("PROCESSED_DIR")