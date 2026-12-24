import json
import torch
from torch import nn
from src.utils.config import load_config, project_path
from src.utils.device import get_device
from src.data.dataloader import build_dataloaders
from src.models.waste_cnn import WasteCNN
from src.training.checkpoint import load_checkpoint
from src.evaluation.metrics import calculate_metrics
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate(config_path=None):
    cfg = load_config(config_path); device = get_device()
    loaders, mapping = build_dataloaders(cfg)
    model = WasteCNN(len(mapping)); ckpt = load_checkpoint(project_path(cfg["model"]["checkpoint"]), model, device)
    if ckpt.get("class_to_idx") and ckpt["class_to_idx"] != mapping:
        raise ValueError("Checkpoint class mapping does not match configs/classes.json")
    criterion = nn.CrossEntropyLoss(); total_loss = 0.0; n = 0; ys=[]; ps=[]
    model.eval()
    with torch.no_grad():
        for x,y in loaders["test"]:
            x,y=x.to(device),y.to(device); logits=model(x); loss=criterion(logits,y)
            total_loss += loss.item()*y.size(0); n += y.size(0)
            ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    names=[k for k,v in sorted(mapping.items(), key=lambda z:z[1])]
    metrics=calculate_metrics(ys,ps,names); metrics["test_loss"]=total_loss/n
    out=project_path("results/reports/test_metrics.json"); out.parent.mkdir(parents=True,exist_ok=True)
    serial={k:v for k,v in metrics.items() if k != "confusion_matrix"}; serial["checkpoint_epoch"]=ckpt.get("epoch")
    out.write_text(json.dumps(serial,indent=2),encoding="utf-8")
    fig_path=project_path("results/figures/confusion_matrix.png"); fig_path.parent.mkdir(parents=True,exist_ok=True)
    plt.figure(figsize=(12,9)); sns.heatmap(metrics["confusion_matrix"],annot=True,fmt="d",cmap="Blues",xticklabels=names,yticklabels=names)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.xticks(rotation=45,ha="right"); plt.tight_layout(); plt.savefig(fig_path,dpi=160); plt.close()
    print(f"Checkpoint epoch: {ckpt.get('epoch')} | Test loss: {metrics['test_loss']:.4f} | Accuracy: {metrics['accuracy']*100:.2f}%")
    print(metrics["report"]); print(f"Saved metrics: {out}"); print(f"Saved confusion matrix: {fig_path}")
    return metrics

if __name__ == "__main__": evaluate()
