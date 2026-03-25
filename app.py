from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import os
from fastapi.middleware.cors import CORSMiddleware

# =======================
# Initialisation FastAPI
# =======================
app = FastAPI(title="Churn Prediction API")

# Autoriser CORS pour Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =======================
# Chargement des modèles
# =======================
try:
    print("🔄 Chargement des modèles...")
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("churn_scaler.pkl")
    encoders = joblib.load("encoders.pkl")
    enc_area = joblib.load("churn_encoder_area.pkl")
    enc_state = joblib.load("churn_encoder_state.pkl")
    print("✅ Tous les modèles chargés avec succès")

except Exception as e:
    print(f"❌ Erreur chargement modèles: {e}")
    raise RuntimeError(f"Erreur lors du chargement des fichiers : {e}")


# =======================
# Schéma d'entrée
# =======================
class ChurnInput(BaseModel):
    area: str
    state: str
    international_plan: str
    voice_mail_plan: str
    number_vmail_messages: int
    total_day_minutes: float
    total_day_calls: int
    total_eve_minutes: float
    total_eve_calls: int
    total_night_minutes: float
    total_night_calls: int
    total_intl_minutes: float
    total_intl_calls: int
    customer_service_calls: int


# =======================
# Route : PREDICT (CORRIGÉE)
# =======================
@app.post("/predict")
def predict(data: ChurnInput):
    try:
        # Conversion en dictionnaire
        d = data.dict()

        print(f"📥 Données reçues: {d}")

        # ENCODAGE CORRIGÉ : Utiliser [[value]] au lieu de [value]
        try:
            print(f"🔄 Encodage area: '{d['area']}'")
            d["area"] = enc_area.transform([[d["area"]]])[0][0]  # ← CORRECTION ICI
            print(f"   → Area encodé: {d['area']}")
        except Exception as e:
            print(f"❌ Erreur encodage area: {e}")
            # Essayer avec une valeur par défaut
            d["area"] = 0

        try:
            print(f"🔄 Encodage state: '{d['state']}'")
            d["state"] = enc_state.transform([[d["state"]]])[0][0]  # ← CORRECTION ICI
            print(f"   → State encodé: {d['state']}")
        except Exception as e:
            print(f"❌ Erreur encodage state: {e}")
            d["state"] = 0

        try:
            print(f"🔄 Encodage international_plan: '{d['international_plan']}'")
            d["international_plan"] = encoders["international_plan"].transform(
                [[d["international_plan"]]]
            )[0][
                0
            ]  # ← CORRECTION ICI
            print(f"   → International plan encodé: {d['international_plan']}")
        except Exception as e:
            print(f"❌ Erreur encodage international_plan: {e}")
            d["international_plan"] = 0

        try:
            print(f"🔄 Encodage voice_mail_plan: '{d['voice_mail_plan']}'")
            d["voice_mail_plan"] = encoders["voice_mail_plan"].transform(
                [[d["voice_mail_plan"]]]
            )[0][
                0
            ]  # ← CORRECTION ICI
            print(f"   → Voice mail plan encodé: {d['voice_mail_plan']}")
        except Exception as e:
            print(f"❌ Erreur encodage voice_mail_plan: {e}")
            d["voice_mail_plan"] = 0

        # Création du tableau dans le bon ordre
        features = [
            d["area"],
            d["state"],
            d["international_plan"],
            d["voice_mail_plan"],
            d["number_vmail_messages"],
            d["total_day_minutes"],
            d["total_day_calls"],
            d["total_eve_minutes"],
            d["total_eve_calls"],
            d["total_night_minutes"],
            d["total_night_calls"],
            d["total_intl_minutes"],
            d["total_intl_calls"],
            d["customer_service_calls"],
        ]

        print(f"📋 Features après encodage: {features}")

        # Conversion en tableau 2D
        X = np.array([features])
        print(f"🔢 Shape du tableau: {X.shape}")

        # Normalisation
        X_scaled = scaler.transform(X)
        print(f"📊 Features après scaling: {X_scaled}")

        # Prédiction
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0][1]

        print(f"🎯 Prédiction: {pred}, Probabilité: {prob}")

        return {
            "prediction": int(pred),
            "probability": float(prob),
            "message": "Churn" if pred == 1 else "No Churn",
        }

    except Exception as e:
        print(f"❌ Erreur complète dans /predict: {e}")
        import traceback

        print(f"🔍 Stack trace: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


# =======================
# Route : GET VALID VALUES
# =======================
@app.get("/valid_values")
def get_valid_values():
    """Retourne les valeurs valides pour les variables catégorielles"""
    try:
        valid_values = {}

        if hasattr(enc_area, "classes_"):
            valid_values["area"] = enc_area.classes_.tolist()
        if hasattr(enc_state, "classes_"):
            valid_values["state"] = enc_state.classes_.tolist()[
                :20
            ]  # Premières 20 valeurs
        if "international_plan" in encoders and hasattr(
            encoders["international_plan"], "classes_"
        ):
            valid_values["international_plan"] = encoders[
                "international_plan"
            ].classes_.tolist()
        if "voice_mail_plan" in encoders and hasattr(
            encoders["voice_mail_plan"], "classes_"
        ):
            valid_values["voice_mail_plan"] = encoders[
                "voice_mail_plan"
            ].classes_.tolist()

        return valid_values
    except Exception as e:
        return {"error": str(e)}


# =======================
# Route Home
# =======================
@app.get("/")
def home():
    return {
        "message": "API Churn Prediction opérationnelle",
        "endpoints": ["/predict", "/retrain", "/docs", "/valid_values"],
        "description": "Utilise /valid_values pour voir les valeurs acceptées",
    }


# =======================
# Route : RETRAIN (SIMPLIFIÉE POUR L'INSTANT)
# =======================
class RetrainParams(BaseModel):
    test_size: float = 0.2
    n_estimators: int = 100


@app.post("/retrain")
def retrain(params: RetrainParams):
    try:
        return {
            "success": True,
            "message": "Fonction retrain prête - à implémenter avec model_pipeline.py",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
