import argparse
import torch
from torch import nn
from src.utils.config import load_config, project_path
from src.utils.device import get_device
from src.utils.seed import set_seed
from src.data.dataloader import build_dataloaders
from src.models.waste_cnn import WasteCNN
from src.training.engine import run_epoch
from src.training.checkpoint import save_checkpoint
from src.utils.logger import get_logger

def train(config_path=None):
    cfg = load_config(config_path); set_seed(int(cfg["project"].get("seed", 42)))
    logger = get_logger(log_file=str(project_path("results/logs/training.log")))
    device = get_device(); logger.info("Device: %s", device)
    loaders, mapping = build_dataloaders(cfg)
    model = WasteCNN(len(mapping)).to(device)
    criterion = nn.CrossEntropyLoss()
    opt_cfg = cfg["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["learning_rate"]), weight_decay=float(opt_cfg.get("weight_decay", 0.0001)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=float(opt_cfg["scheduler_factor"]), patience=int(opt_cfg["scheduler_patience"]), min_lr=float(opt_cfg["min_learning_rate"]))
    best = float("inf"); stale = 0; epochs = int(opt_cfg["epochs"]); patience = int(opt_cfg["early_stopping_patience"])
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, loaders["train"], criterion, device, optimizer, f"Epoch {epoch}/{epochs} train")
        va = run_epoch(model, loaders["validation"], criterion, device, description=f"Epoch {epoch}/{epochs} validation")
        scheduler.step(va["loss"]); logger.info("Epoch %d | train loss %.4f acc %.4f | val loss %.4f acc %.4f", epoch, tr["loss"], tr["accuracy"], va["loss"], va["accuracy"])
        save_checkpoint(project_path("models/last_checkpoint.pth"), model, optimizer, scheduler, epoch, va["loss"], mapping)
        if va["loss"] < best:
            best = va["loss"]; stale = 0
            save_checkpoint(project_path(cfg["model"]["checkpoint"]), model, optimizer, scheduler, epoch, best, mapping)
            logger.info("Saved new best checkpoint.")
        else:
            stale += 1
        if stale >= patience:
            logger.info("Early stopping at epoch %d", epoch); break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default=None)
    train(parser.parse_args().config)
