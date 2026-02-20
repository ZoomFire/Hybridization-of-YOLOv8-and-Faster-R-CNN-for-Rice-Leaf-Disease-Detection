# terminal_report2.py
# AgroGuard-X : Final Risk & Advisory Report (v2)

from datetime import datetime

PESTICIDE_TABLE = {
    "leaf_blast": ("Tricyclazole", "0.6 g/L water"),
    "brown_spot": ("Mancozeb", "2 g/L water"),
    "bacterial_blight": ("Streptocycline", "0.1 g/L water"),
    "insect": ("Imidacloprid", "0.3 ml/L water"),
    "healthy": ("None", "No treatment required")
}

def calculate_severity(confidence, damage):
    if confidence >= 80 or damage >= 30:
        return "High"
    elif confidence >= 50 or damage >= 15:
        return "Medium"
    return "Low"

def calculate_final_risk(severity, weather_risk):
    if severity == "High" or weather_risk == "High":
        return "High Risk"
    elif severity == "Medium" or weather_risk == "Medium":
        return "Moderate Risk"
    return "Low Risk"

def print_terminal_report2(disease, confidence, damage_area, weather_risk):
    severity = calculate_severity(confidence, damage_area)
    final_risk = calculate_final_risk(severity, weather_risk)

    pesticide, dosage = PESTICIDE_TABLE.get(
        disease, ("Consult Expert", "N/A")
    )

    print("\n🌾 AgroGuard-X : Rice Disease Risk & Advisory System")
    print("-" * 65)
    print(f"{datetime.now()} : Inference Completed\n")

    print(f"🐛 Disease Detected      : {disease}")
    print(f"📊 Model Confidence     : {confidence:.2f}%")
    print(f"📉 Damage Area          : {damage_area:.2f}%")
    print(f"⚠️  Disease Severity    : {severity}")
    print(f"🌦️  Weather Risk Factor : {weather_risk}")
    print(f"🚨 Final Risk Level     : {final_risk}\n")

    print("💊 Recommended Treatment:")
    print(f"   Pesticide : {pesticide}")
    print(f"   Dosage    : {dosage}")

    print("-" * 65)
