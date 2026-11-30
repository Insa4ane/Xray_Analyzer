import logging
import tempfile
import os
from pydantic import BaseModel
import numpy as np
from sympy.stats.rv import probability

from DataLoader.Loader import DataLoader
from agent.XGBoostAgent import XGBoostAgent
from agent.XrayAgent import XrayAgent
import io
from PIL import Image
import torch as tc
class PredictionResponse(BaseModel):
    is_healthy: bool
    findings: dict[str, float]
    top_finding: str
    confidence: float

NON_DISEASE = ("No Finding", "Support Devices")

class Server:
    def __init__(self):
        self.agent, self.classifier = self._get_agents()

    @staticmethod
    def _get_agents():
        try:
            agent = XrayAgent()
            if not agent.load_model():
                logging.error("Brak zapisanego modelu CNN — uruchom train.py")
                return None, None

            classifier = XGBoostAgent(agent)
            if not classifier.load_model():
                logging.error("Brak zapisanego modelu XGBoost — uruchom train.py")
                return None, None

            return agent, classifier
        except Exception as e:
            logging.error(f"We cannot launch a server: {e}")
            return None, None

    def predict(self, uploaded_files):
        try:
            dataset = []
            with tempfile.TemporaryDirectory() as tmp_dir:
                directories = self._get_directories(uploaded_files, tmp_dir)
                if not directories:
                    return []
                loader = DataLoader()
                for directory in directories:
                    image_tmp = loader.process_image(directory)
                    if image_tmp is not None:
                        dataset.append(image_tmp)
            if not dataset:
                return []
            X = np.array(dataset).reshape(-1, 1, self.agent.size, self.agent.size) / 255.0
            X = tc.tensor(X, dtype=tc.float32)
            probs = self.classifier.predict(X)
            if probs is None:
                return None
            return [self._to_response(row) for row in probs]
        except Exception as e:
            logging.error(f"We cannot predict {e}")
            return None
    def _to_response(self, row):
        findings = {label: float(p) for label, p in zip(self.agent.labels, row)}
        healthy = findings.get("No Finding", 0.0) >= 0.5
        diseases = {l: p for l, p in findings.items() if l not in NON_DISEASE}
        if healthy or not diseases:
            top, conf = "No Finding", findings.get("No Finding", 0.0)
        else:
            top = max(diseases, key=diseases.get)
            conf = diseases[top]
        return PredictionResponse(is_healthy=healthy, findings=findings, top_finding=top, confidence=conf)

    @staticmethod
    def _get_directories(uploaded_files, tmp_dir):
        try:
            files_dir=[]
            for i, uploaded_file in enumerate(uploaded_files):
                file=io.BytesIO(uploaded_file)
                image_tmp=Image.open(file)
                file_name=f"image_{i}.jpg"
                directory=os.path.join(tmp_dir,file_name)
                image_tmp.save(directory, format="JPEG")
                files_dir.append(directory)
            return files_dir
        except Exception as e:
            logging.error(f"We cannot return directories (ERROR in server): {e}")
            return []

































