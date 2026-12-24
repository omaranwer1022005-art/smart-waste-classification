from pathlib import Path
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

class WasteDataset(Dataset):
    """Image dataset backed by a CSV with image_path, label and split columns."""
    def __init__(self, dataframe: pd.DataFrame, class_to_idx: dict[str, int], transform=None, image_root: str | Path | None = None):
        required = {"image_path", "label"}
        missing = required - set(dataframe.columns)
        if missing:
            raise ValueError(f"Dataset CSV is missing columns: {sorted(missing)}")
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.image_root = Path(image_root).expanduser() if image_root else None
        unknown = sorted(set(self.dataframe.label.astype(str)) - set(class_to_idx))
        if unknown:
            raise ValueError(f"Labels not present in class mapping: {unknown}")

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(str(raw_path)).expanduser()
        if p.is_file():
            return p
        # CSV paths were originally recorded in Colab. Rebase them onto local image_root.
        if self.image_root is not None:
            candidates = [self.image_root / p.name, self.image_root / Path(str(raw_path)).parent.name / p.name]
            for candidate in candidates:
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"Image not found: {raw_path}. Check data.image_root in configs/config.yaml.")

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = self._resolve_path(row.image_path)
        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise RuntimeError(f"Could not read image: {image_path}") from exc
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_to_idx[str(row.label)]
