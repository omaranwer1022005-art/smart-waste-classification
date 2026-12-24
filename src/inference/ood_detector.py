"""Simple confidence/entropy rejection baseline, not a certified OOD detector."""
import torch

def reject_uncertain(logits: torch.Tensor, min_confidence: float=0.60, max_entropy: float=1.75) -> dict:
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise ValueError("Expected logits with shape [1, number_of_classes].")
    probs=torch.softmax(logits,dim=1)[0]
    confidence,index=probs.max(dim=0)
    entropy=-(probs*torch.log(probs.clamp_min(1e-12))).sum()
    return {"accepted": bool(confidence.item() >= min_confidence and entropy.item() <= max_entropy), "confidence": confidence.item(), "entropy": entropy.item(), "predicted_index": int(index)}
