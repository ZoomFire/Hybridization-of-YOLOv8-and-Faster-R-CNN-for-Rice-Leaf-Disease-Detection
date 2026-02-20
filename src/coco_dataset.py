import torch
from torchvision.datasets import CocoDetection
from torchvision import transforms


class CocoDataset(CocoDetection):
    def __init__(self, img_dir, ann_file):
        super().__init__(img_dir, ann_file)
        self.transform = transforms.ToTensor()

    def __getitem__(self, idx):
        img, anns = super().__getitem__(idx)
        img = self.transform(img)

        boxes = []
        labels = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)
        }

        return img, target
