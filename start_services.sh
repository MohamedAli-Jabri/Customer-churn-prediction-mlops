#!/bin/bash

# Script pour démarrer tous les services

echo "🚀 Démarrage des services..."

# 1. Démarrer MLflow Tracking Server (en arrière-plan)
echo "📊 Démarrage du serveur MLflow sur le port 5000..."
mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri sqlite:////mlflow/mlruns/mlflow.db \
    --default-artifact-root /mlflow/artifacts \
    --serve-artifacts &

# Attendre que MLflow soit prêt
sleep 3

# 2. Démarrer FastAPI (en arrière-plan)
echo "⚡ Démarrage de FastAPI sur le port 8000..."
uvicorn app:app --host 0.0.0.0 --port 8000 &

# 3. Démarrer Streamlit (en arrière-plan)
echo "📈 Démarrage de Streamlit sur le port 8501..."
streamlit run app_streamlit.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true &

# 4. Attendre la terminaison de tous les processus
echo "✅ Tous les services sont en cours d'exécution."
echo "   - MLflow:   http://localhost:5000"
echo "   - FastAPI:  http://localhost:8000"
echo "   - Streamlit: http://localhost:8501"
echo ""
echo "📝 Pour arrêter tous les services, appuyez sur Ctrl+C"

# Garder le script en cours d'exécution
wait
