# details.py
from predict_yolo import predict_disease
from terminal_report2 import print_terminal_report2
from weather_risk import calculate_weather_risk

import sys
from predict_yolo import predict_disease
from terminal_report import print_terminal_report
from weather_risk import calculate_weather_risk


# ----------------------------
# WEATHER INPUT (OFFLINE MOCK)
# ----------------------------
def get_weather():
    temperature = 28   # °C
    humidity = 78      # %
    rainfall = 12      # mm/day
    return temperature, humidity, rainfall


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage:")
        print("python details.py <leaf_image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    print(f"\n📷 Image received : {image_path}")
    print("🔍 Running YOLO inference...\n")

    # 1️⃣ YOLO prediction
    disease, confidence, damage = predict_disease(image_path)

    # 2️⃣ Weather risk calculation
    temp, hum, rain = get_weather()
    weather_risk = calculate_weather_risk(temp, hum, rain)

    
print_terminal_report2(
    disease,
    confidence,
    damage,
    weather_risk
)
