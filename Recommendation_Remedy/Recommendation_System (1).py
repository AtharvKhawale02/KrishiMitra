import pandas as pd

df = pd.read_csv("Recommendation_System.csv")

def get_recommendation(disease_name):
    match = df[
        df["Disease Name (English)"]
        .str.lower()
        .str.strip()
        == disease_name.lower().strip()
    ]

    if match.empty:
        return {
            "error": "No recommendation available for this disease"
        }

    row = match.iloc[0]

    return {
        "plant": row["Plant Name"],
        "disease_en": row["Disease Name (English)"],
        "disease_hi": row["Disease Name (Hindi)"],
        "disease_mr": row["Disease Name (Marathi)"],
        "reasons": row["Reasons of Disease"],
        "symptoms": row["Symptoms of Disease"],
        "chemical_pesticide": row["Chemical Pesticide (Name & Dosage)"],
        "organic_remedy": row["Organic / Natural Remedy"],
        "long_term_solution": row["Long-Term Solution"]
    }