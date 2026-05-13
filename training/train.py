import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.dataset import ToothFairyDataset
from training.model import UNet3D


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dice_loss(logits, target, num_classes=44, smooth=1e-6):
    probs = F.softmax(logits, dim=1)
    target_onehot = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()
    intersect = torch.sum(probs * target_onehot, dim=(2, 3, 4))
    probs_sum = torch.sum(probs, dim=(2, 3, 4))
    target_sum = torch.sum(target_onehot, dim=(2, 3, 4))
    dice = (2.0 * intersect + smooth) / (probs_sum + target_sum + smooth)
    return 1.0 - dice.mean()


def run_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, masks in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss_ce = F.cross_entropy(logits, masks)
        loss_dice = dice_loss(logits, masks)
        loss = loss_ce + loss_dice
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Val", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss_ce = F.cross_entropy(logits, masks)
            loss_dice = dice_loss(logits, masks)
            total_loss += (loss_ce + loss_dice).item() * images.size(0)
    return total_loss / len(loader.dataset)


def save_csv(log_path, rows):
    header = ["epoch", "train_loss", "val_loss"]
    with open(log_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    cfg = load_config("config.yaml")
    set_seed(cfg["seed"])

    train_ds = ToothFairyDataset(cfg["train_split"], cfg["data_root"], patch_size=cfg["patch_size"], augment=True)
    val_ds = ToothFairyDataset(cfg["val_split"], cfg["data_root"], patch_size=cfg["patch_size"], augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = UNet3D(in_channels=1, num_classes=44).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    checkpoint_dir = cfg["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_val = float("inf")
    history = []

    for epoch in range(1, cfg["num_epochs"] + 1):
        print(f"Epoch {epoch}/{cfg['num_epochs']}")
        train_loss = run_epoch(model, train_loader, optimizer, device)
        val_loss = float("nan")

        if epoch % 5 == 0:
            val_loss = validate(model, val_loader, device)
            print(f"Validation loss: {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                best_path = os.path.join(checkpoint_dir, "best_model.pth")
                torch.save(model.state_dict(), best_path)
                print(f"Saved best model: {best_path}")

        if epoch % 10 == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        save_csv(os.path.join(checkpoint_dir, "loss_log.csv"), history)

    print("Training complete.")


if __name__ == "__main__":
    main()
