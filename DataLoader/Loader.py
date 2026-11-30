import os
import numpy as np
from config.config import META_DIR, IMG_SIZE, CHECXPERT_FILE, SPLIT_FILE, META_FILE, DROP_LABELS, IMAGE_DIR, \
    LABELS, MISSING_AS, UNCERTAIN_AS, MAX_TRAIN_ROWS, SEED
import cv2
import logging
import pandas as pd
class DataLoader:

    def __init__(self):
        self.size=IMG_SIZE
        self.meta_dir=META_DIR #directory for metadata
        self.image_dir = IMAGE_DIR

    #process image for pyspark
    def process_image(self, image_path:str, clipLimit=2.0, tileGridSize=(8,8)):
        try:
            img_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img_array is None:
                return None
            clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize) #better contrast, if sth is not that way you want, you'll change parameters (e.g (10,10))
            img_array = clahe.apply(img_array) #we apply the contrast
            return cv2.resize(img_array, (self.size, self.size))
        except Exception as e:
            logging.warning(f"Warning! {e}")
            return None

    def load_image(self, relative_path: str):
        return self.process_image(os.path.join(self.image_dir or "", relative_path))

    def build_dataset(self):
        if self.meta_dir is None or not os.path.isdir(self.meta_dir):
            logging.error(f"Error! meta_dir '{self.meta_dir}' does not exist (set META_DIR in .env)")
            raise FileNotFoundError(self.meta_dir)

        chex=pd.read_csv(os.path.join(self.meta_dir, CHECXPERT_FILE))
        split=pd.read_csv(os.path.join(self.meta_dir, SPLIT_FILE))
        meta=pd.read_csv(os.path.join(self.meta_dir, META_FILE), usecols=["dicom_id", "ViewPosition"])
        if chex.empty or split.empty or meta.empty:
            logging.error(f"Error! {chex.shape} or {split.shape} or {meta.shape} are empty")
            raise ValueError(f"{chex.shape} and {split.shape} or {meta.shape} are empty")
        merge=pd.merge(split, meta, on='dicom_id')
        merge=merge[merge["ViewPosition"].isin(['AP', 'PA'])]
        dataset=pd.merge(merge, chex, on=['study_id', 'subject_id']) #merged arrays
        subject = dataset["subject_id"].astype(str)
        dataset['path']= (
                "files/p" + subject.str[:2]
        + "/p" + subject
        + "/s" + dataset["study_id"].astype(str)
        + "/" + dataset["dicom_id"] + ".jpg"
        )
        dataset = dataset[~(dataset[DROP_LABELS] == 1).any(axis=1)]
        dataset = dataset.drop(columns=DROP_LABELS)
        dataset[LABELS] = (dataset[LABELS]
                           .fillna(MISSING_AS)
                           .replace(-1.0, UNCERTAIN_AS)
                           .astype(np.float32))
        return dataset.reset_index(drop=True)

    def split_data(self): #main function
        dataset = self.build_dataset() #build dataset
        #split for train/test sets
        train=dataset[dataset["split"] == 'train']
        test=dataset[dataset["split"] == 'test']
        val=dataset[dataset["split"] == 'validate']
        if MAX_TRAIN_ROWS:
            train = train.sample(n=min(MAX_TRAIN_ROWS, len(train)), random_state=SEED)
            val = val.sample(n=min(MAX_TRAIN_ROWS // 5, len(val)), random_state=SEED)
            test = test.sample(n=min(MAX_TRAIN_ROWS // 5, len(test)), random_state=SEED)
        return train, val, test

    @staticmethod
    def count_labels(train) -> dict:
        counts = {label: int(train[label].sum()) for label in LABELS}
        counts["n"] = len(train)
        return counts












