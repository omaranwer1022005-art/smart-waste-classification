from pathlib import Path
import json
import pandas as pd
from torch.utils.data import DataLoader
from src.data.dataset import WasteDataset
from src.data.transforms import build_transforms
from src.utils.config import project_path

def load_class_mapping(path=None):
    p = project_path(path or "configs/classes.json")
    with p.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    mapping = {str(k): int(v) for k, v in mapping.items()}
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Class indices must be contiguous and start at zero.")
    return mapping

def build_dataloaders(config: dict):
    csv_path = project_path(config["data"]["splits_csv"])
    if not csv_path.is_file():
        raise FileNotFoundError(f"Splits CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "split" not in df.columns:
        raise ValueError("Splits CSV must contain a 'split' column.")
    mapping = load_class_mapping()
    train_tf, eval_tf = build_transforms(int(config["data"].get("image_size", 224)))
    root = project_path(config["data"]["image_root"])
    batch = int(config["data"].get("batch_size", 32))
    workers = int(config["data"].get("num_workers", 0))
    pin = bool(config["data"].get("pin_memory", True))
    loaders = {}
    for split, tf, shuffle in [("train", train_tf, True), ("validation", eval_tf, False), ("test", eval_tf, False)]:
        part = df[df.split.astype(str).str.lower() == split].copy()
        if part.empty:
            raise ValueError(f"No records found for split '{split}'.")
        ds = WasteDataset(part, mapping, tf, root)
        loaders[split] = DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=pin and __import__('torch').cuda.is_available())
    return loaders, mapping
