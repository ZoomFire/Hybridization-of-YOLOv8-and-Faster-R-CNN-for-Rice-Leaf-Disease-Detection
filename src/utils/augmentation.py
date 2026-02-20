import cv2
import random

def augment_image(img):
    if random.random() > 0.5:
        img = cv2.flip(img, 1)  # horizontal flip

    if random.random() > 0.5:
        img = cv2.convertScaleAbs(img, alpha=1.2, beta=20)  # brightness

    return img
