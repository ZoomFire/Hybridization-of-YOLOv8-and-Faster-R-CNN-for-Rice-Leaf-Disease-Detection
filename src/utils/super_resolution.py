import torch
import cv2
import numpy as np

class ESRGAN:
    def __init__(self, model_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.load(model_path, map_location=self.device)
        self.model.eval()

    def upscale(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
        img = img.to(self.device)

        with torch.no_grad():
            out = self.model(img)

        out = out.squeeze().permute(1, 2, 0).cpu().numpy()
        out = (out * 255).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def upscale_image(input_path, output_path):
    sr = ESRGAN("models/ESRGAN_x4.pth")
    img = cv2.imread(input_path)
    sr_img = sr.upscale(img)
    cv2.imwrite(output_path, sr_img)
