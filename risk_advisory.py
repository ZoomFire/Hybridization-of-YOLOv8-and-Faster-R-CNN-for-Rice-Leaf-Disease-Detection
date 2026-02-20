def severity_from_confidence(conf):
    if conf >= 0.85:
        return "High"
    elif conf >= 0.60:
        return "Medium"
    else:
        return "Low"


def risk_level(severity, damage_area):
    if severity == "High" or damage_area > 30:
        return "High Risk"
    elif severity == "Medium" or damage_area > 10:
        return "Medium Risk"
    else:
        return "Low Risk"


ADVISORY = {
    "blast": "Apply Tricyclazole fungicide. Avoid excess nitrogen.",
    "insect": "Use neem oil or biological pest control.",
    "leaf_folder": "Encourage natural predators. Light pesticide spray.",
    "brown_spot": "Balanced fertilizer + Mancozeb spray.",
    "tungro": "Control leafhoppers and remove infected plants.",
    "healthy": "No action required. Crop is healthy."
}


def generate_report(disease, confidence, damage_area):
    severity = severity_from_confidence(confidence)
    risk = risk_level(severity, damage_area)
    advice = ADVISORY.get(disease, "Consult agriculture expert.")

    print("\n🌾 AgroGuard-X : Rice Disease Risk & Advisory System")
    print("-"*50)
    print(f"🦠 Disease Detected : {disease}")
    print(f"📊 Confidence       : {confidence*100:.2f}%")
    print(f"⚠ Severity Level   : {severity}")
    print(f"📐 Damage Area     : {damage_area:.2f}%")
    print(f"🚨 Risk Level      : {risk}")
    print("\n💡 Advisory:")
    print(advice)
