FROM python:3.12-slim

WORKDIR /app

# Dépendances système (pour numpy, sklearn, mlflow, etc.)
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    build-essential \
    curl \
    wget \
    sqlite3 \
    libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    streamlit \
    uvicorn \
    fastapi \
    mlflow

# Copier le projet
COPY . .

# Créer les répertoires pour MLflow
RUN mkdir -p /mlflow/mlruns /mlflow/artifacts

# Ports exposés
# - 5000 : MLflow UI
# - 8000 : FastAPI
# - 8501 : Streamlit
EXPOSE 5000 8000 8501

# Script de démarrage
COPY start_services.sh .
RUN chmod +x start_services.sh

# Point d'entrée
CMD ["./start_services.sh"]
