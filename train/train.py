import logging
import os
from DataLoader.XrayDataset import XrayDataset
from DataLoader.Loader import DataLoader
from agent.XrayAgent import XrayAgent
from agent.XGBoostAgent import XGBoostAgent
from config.config import PATH_HISTORY
from DataLoader.ImageStore import prepare_images

os.makedirs(PATH_HISTORY, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(PATH_HISTORY, "train.log"), encoding="utf-8"),
    ],
)


def main():
    try:
        loader = DataLoader()
        train, val, test = loader.split_data()
        image_loader, (train, val, test) = prepare_images(loader, train, val, test)
        logging.info(f"Rows: train {len(train)}, val {len(val)}, test {len(test)}")

        counts = loader.count_labels(train)
        agent = XrayAgent()
        pos_weight = agent.compute_pos_weight(counts, agent.labels)
        logging.info(f"Positives per label in train: {counts}")

        make = lambda df: XrayDataset(df, agent.labels, image_loader)
        train_ds, val_ds, test_ds = make(train), make(val), make(test)

        history, result_agent = agent.run(train_ds, val_ds, test_ds, pos_weight)
        if not (history and result_agent):
            logging.error("Training of XrayAgent failed")
            return False
        logging.info(f"result agent: macro AUROC {result_agent['auroc_macro']:.4f}")

        agent.save_model()
        if not agent.save_history_and_results(history, result_agent):
            logging.warning("History and results of XrayAgent were not saved")

        classifier = XGBoostAgent(agent)
        result_xgb = classifier.run(train_ds, test_ds)
        if not result_xgb:
            logging.error("Training of XGBoostAgent failed")
            return False

        classifier.save_model()
        return bool(classifier.save_results(result_xgb))
    except Exception as e:
        logging.error(f"Something's gone wrong with train. {e}")
        return False


if __name__ == "__main__":
    main()