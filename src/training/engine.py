import torch
from tqdm import tqdm

def run_epoch(model, loader, criterion, device, optimizer=None, description="Evaluation"):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = samples = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc=description, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            n = labels.size(0)
            total_loss += loss.item() * n
            correct += (logits.argmax(1) == labels).sum().item()
            samples += n
    if samples == 0:
        raise RuntimeError("DataLoader produced no samples.")
    return {"loss": total_loss / samples, "accuracy": correct / samples}
