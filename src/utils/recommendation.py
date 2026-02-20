# src/utils/recommendation.py

TREATMENT_DB = {
    "blast": {
        "Mild": "Spray Tricyclazole (0.6 g/L)",
        "Moderate": "Spray Isoprothiolane",
        "Severe": "Use systemic fungicide + remove infected plants"
    },
    "brown_spot": {
        "Mild": "Apply Mancozeb",
        "Moderate": "Apply Carbendazim",
        "Severe": "Fungicide rotation + field sanitation"
    },
    "bacterial_blight": {
        "Mild": "Balanced fertilizer, avoid excess nitrogen",
        "Moderate": "Spray Streptocycline",
        "Severe": "Remove affected plants + copper spray"
    },
    "tungro": {
        "Mild": "Control leafhoppers",
        "Moderate": "Neem oil spray",
        "Severe": "Remove infected plants immediately"
    }
}

def get_recommendation(disease, level):
    return TREATMENT_DB.get(disease, {}).get(level, "Consult agricultural expert")
