# --- utiliser bash ---
SHELL := /bin/bash

# ================================
# Variables Générales
# ================================
ENV := venv
PYTHON := $(ENV)/bin/python
PIP := $(ENV)/bin/pip
REQ := requirements.txt

API_FILE := app.py
STREAMLIT_FILE := app_streamlit.py

# ================================
# Variables MLflow
# ================================
MLFLOW_PORT := 5000
MLFLOW_BACKEND := sqlite:///mlflow.db

# ================================
# Variables DOCKER
# ================================
DOCKER_IMAGE_NAME := jabri_mohamedali_mlops
DOCKERHUB_USERNAME := mohamedalijabri
CONTAINER_NAME := container_mohamed_ali_jabri_4ds6_mlops_app
FASTAPI_PORT := 8000
STREAMLIT_PORT := 8501
VERSION := latest

# ================================
# 1. INSTALLATION ENVIRONNEMENT
# ================================
install:
	@echo "Création de l'environnement virtuel et installation des dépendances..."
	@test -d $(ENV) || python3 -m venv $(ENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r $(REQ)

# ================================
# 2. QUALITÉ DU CODE
# ================================
format: install
	@echo "Formatage du code avec black..."
	$(ENV)/bin/black . --exclude "venv|__pycache__|mlruns|mlflow_artifacts"

security: install
	@echo "Vérification de la sécurité avec bandit..."
	$(ENV)/bin/bandit -r . || true

quality: format security
	@echo "Qualité du code OK."

# ================================
# 3. PIPELINE ML (MLOps)
# ================================
prepare: install
	@echo "Préparation des données..."
	$(PYTHON) main.py prepare

train: install
	@echo "Entraînement du modèle..."
	$(PYTHON) main.py train

evaluate: install
	@echo "Évaluation du modèle..."
	$(PYTHON) main.py evaluate

# ================================
# 4. MLFLOW
# ================================
mlflow-ui: 
	@echo "📊 Lancement de MLflow UI..."
	$(ENV)/bin/mlflow ui \
		--backend-store-uri $(MLFLOW_BACKEND) \
		--host 0.0.0.0 \
		--port $(MLFLOW_PORT)

mlflow-clean:
	@echo "🧹 Nettoyage MLflow..."
	rm -rf mlruns mlflow.db mlflow_artifacts
	@echo "✅ MLflow nettoyé"

mlflow-all: prepare train evaluate
	@echo "📈 Pipeline ML terminé – MLflow UI lancé"
	@echo "👉 http://localhost:$(MLFLOW_PORT)"
	$(ENV)/bin/mlflow ui \
		--backend-store-uri $(MLFLOW_BACKEND) \
		--host 0.0.0.0 \
		--port $(MLFLOW_PORT)

# ================================
# 5. TESTS
# ================================
test: install
	@echo "Exécution des tests unitaires..."
	$(PYTHON) test_environment.py

# ================================
# 6. LANCEMENT DES APPS (LOCAL)
# ================================
run-api: install
	@echo "🚀 Lancement FastAPI..."
	$(ENV)/bin/uvicorn $(API_FILE):app --reload --host 0.0.0.0 --port $(FASTAPI_PORT)

run-streamlit: install
	@echo "🌟 Lancement Streamlit..."
	$(ENV)/bin/streamlit run $(STREAMLIT_FILE)

# ================================
# 7. DOCKER
# ================================
docker-build:
	@echo "[DOCKER] Construction image..."
	docker build -t $(DOCKER_IMAGE_NAME) .

docker-run:
	@echo "[DOCKER] Lancement conteneur..."
	docker run -d \
		-p $(FASTAPI_PORT):$(FASTAPI_PORT) \
		-p $(STREAMLIT_PORT):$(STREAMLIT_PORT) \
		--name $(CONTAINER_NAME) \
		$(DOCKER_IMAGE_NAME)

docker-stop:
	@echo "[DOCKER] Arrêt conteneur..."
	docker stop $(CONTAINER_NAME) && docker rm $(CONTAINER_NAME)

docker-logs:
	docker logs -f $(CONTAINER_NAME)

docker-login:
	docker login

docker-tag:
	docker tag $(DOCKER_IMAGE_NAME) \
	$(DOCKERHUB_USERNAME)/$(DOCKER_IMAGE_NAME):$(VERSION)

docker-push: docker-tag
	docker push $(DOCKERHUB_USERNAME)/$(DOCKER_IMAGE_NAME):$(VERSION)

docker-test:
	@curl -f http://localhost:$(FASTAPI_PORT)/docs && echo "API OK"
	@curl -f http://localhost:$(STREAMLIT_PORT) && echo "Streamlit OK"

docker-all: docker-build docker-run docker-test
	@echo "🎉 Docker prêt"

# ================================
# 8. PIPELINE GLOBAL
# ================================
all: prepare train evaluate test
	@echo "✅ Pipeline MLOps complet exécuté"
	@echo "📊 MLflow : http://localhost:$(MLFLOW_PORT)"

# ================================
# 9. AIDE
# ================================
help:
	@echo ""
	@echo "COMMANDES DISPONIBLES :"
	@echo ""
	@echo "  ENVIRONNEMENT :"
	@echo "    make install"
	@echo ""
	@echo "  PIPELINE ML :"
	@echo "    make prepare | train | evaluate | all"
	@echo ""
	@echo "  MLFLOW :"
	@echo "    make mlflow-ui | mlflow-all | mlflow-clean"
	@echo ""
	@echo "  APPS :"
	@echo "    make run-api | run-streamlit"
	@echo ""
	@echo "  DOCKER :"
	@echo "    make docker-all | docker-push"
	@echo ""

