# weather_risk.py

def calculate_weather_risk(temperature, humidity, rainfall):
    risk_score = 0

    if temperature >= 25:
        risk_score += 1
    if humidity >= 70:
        risk_score += 2
    if rainfall >= 10:
        risk_score += 2

    if risk_score >= 4:
        return "High"
    elif risk_score >= 2:
        return "Medium"
    else:
        return "Low"
