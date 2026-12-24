import torch
from src.inference.ood_detector import reject_uncertain

def test_reject_uncertain_output():
    result=reject_uncertain(torch.zeros(1,9))
    assert result["accepted"] is False
    assert 0 <= result["confidence"] <= 1
