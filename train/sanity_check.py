import logging

import torch as tc
from torch.utils.data import DataLoader as TorchLoader
from DataLoader.ImageStore import prepare_images
from DataLoader.Loader import DataLoader
from DataLoader.XrayDataset import XrayDataset
from agent.XrayAgent import XrayAgent

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(), logging.FileHandler("sanity_check.log")]
)


def main(n_samples: int = 32, steps: int = 300):
    tc.manual_seed(42)
    loader = DataLoader()
    train, _, _ = loader.split_data()
    image_loader, (train,) = prepare_images(loader, train)
    agent = XrayAgent()
    agent.train()
    for m in agent.modules():
        if isinstance(m, (tc.nn.Dropout, tc.nn.Dropout2d)):
            m.eval()

    subset = train.sample(n=min(n_samples, len(train)), random_state=42)
    ds = XrayDataset(subset, agent.labels, image_loader)
    X, y = next(iter(TorchLoader(ds, batch_size=len(ds))))
    X, y = X.to(agent.device), y.to(agent.device)
    logging.info(f"Batch: {len(y)} images, positives per label: "
                 f"{dict(zip(agent.labels, y.sum(0).int().tolist()))}")

    criterion = tc.nn.BCEWithLogitsLoss()
    optimizer = tc.optim.Adam(agent.parameters(), lr=1e-3)
    first_loss = None
    for step in range(steps):
        optimizer.zero_grad()
        logits = agent(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        first_loss = first_loss if first_loss is not None else loss.item()
        if step % 10 == 0 or step == steps - 1:
            acc = ((tc.sigmoid(logits) > 0.5).float() == y).float().mean().item() * 100
            logging.info(f"step {step:3d} | loss {loss.item():.4f} | label accuracy {acc:.1f}%")
    logging.info(f"loss {first_loss:.4f} -> {loss.item():.4f}")
    return first_loss, loss.item()


if __name__ == "__main__":
    main()