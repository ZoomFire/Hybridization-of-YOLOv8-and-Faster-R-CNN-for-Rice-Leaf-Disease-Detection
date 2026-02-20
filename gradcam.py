import torch
import cv2
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image


def generate_gradcam(model_path, image_path):
    model = YOLO(model_path)
    net = model.model
    net.eval()

    # ----------------------------
    # Find LAST Conv2d layer safely
    # ----------------------------
    target_layer = None
    for layer in reversed(list(net.modules())):
        if isinstance(layer, torch.nn.Conv2d):
            target_layer = layer
            break

    if target_layer is None:
        raise RuntimeError("❌ No Conv2d layer found for Grad-CAM")

    gradients = []
    activations = []

    def forward_hook(_, __, output):
        activations.append(output)

    def backward_hook(_, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    # ----------------------------
    # Image preprocessing
    # ----------------------------
    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    x = transform(img).unsqueeze(0)
    x.requires_grad = True

    # ----------------------------
    # Forward + Backward
    # ----------------------------
    out = net(x)
    class_idx = out.argmax(dim=1)
    out[0, class_idx].backward()

    grads = gradients[0].detach().cpu().numpy()[0]
    acts = activations[0].detach().cpu().numpy()[0]

    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    original = cv2.cvtColor(np.array(img.resize((224, 224))), cv2.COLOR_RGB2BGR)

    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
    return overlay
