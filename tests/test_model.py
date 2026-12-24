import torch
from src.models.waste_cnn import WasteCNN

def test_model_output_shape():
    model=WasteCNN(num_classes=9).eval()
    with torch.inference_mode(): out=model(torch.randn(2,3,224,224))
    assert out.shape == (2,9)
