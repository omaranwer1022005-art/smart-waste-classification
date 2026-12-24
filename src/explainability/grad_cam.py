import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from src.data.transforms import build_transforms, IMAGENET_MEAN, IMAGENET_STD

def generate_gradcam(model, image_path, target_layer=None, image_size=224, device=None):
    """Generate a normalized Grad-CAM heatmap for the final convolution layer."""
    device=device or next(model.parameters()).device
    target_layer=target_layer or model.conv4
    activations={}; gradients={}
    def forward_hook(_m,_i,out): activations["value"]=out
    def backward_hook(_m,_gi,go): gradients["value"]=go[0]
    h1=target_layer.register_forward_hook(forward_hook); h2=target_layer.register_full_backward_hook(backward_hook)
    try:
        _,tf=build_transforms(image_size)
        with Image.open(image_path) as im: original=im.convert("RGB"); x=tf(original).unsqueeze(0).to(device)
        model.eval(); model.zero_grad(set_to_none=True); logits=model(x); idx=int(logits.argmax(1).item()); logits[0,idx].backward()
        weights=gradients["value"].mean(dim=(2,3),keepdim=True)
        cam=F.relu((weights*activations["value"]).sum(dim=1,keepdim=True))
        cam=F.interpolate(cam,size=(image_size,image_size),mode="bilinear",align_corners=False)[0,0]
        cam=cam.detach().cpu().numpy(); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        return original,cam,idx
    finally:
        h1.remove(); h2.remove()
