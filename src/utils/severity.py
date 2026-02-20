# src/utils/severity.py

def calculate_severity(box, img_width, img_height):
    _, _, w, h = box
    diseased_area = (w * img_width) * (h * img_height)
    total_area = img_width * img_height
    severity_percent = (diseased_area / total_area) * 100
    return round(severity_percent, 2)


def severity_level(severity):
    if severity <= 10:
        return "Mild"
    elif severity <= 30:
        return "Moderate"
    else:
        return "Severe"
