from pathlib import Path
import torch

def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch=0, val_loss=None, class_to_idx=None, extra=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"epoch": int(epoch), "model_state_dict": model.state_dict(), "val_loss": val_loss, "class_to_idx": class_to_idx or {}}
    if optimizer is not None: payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None: payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra: payload.update(extra)
    torch.save(payload, path)

def load_checkpoint(path, model, device):
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(f"Checkpoint not found: {path}")
    # Load tensor/primitive checkpoint data without enabling arbitrary pickle execution.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return checkpoint
