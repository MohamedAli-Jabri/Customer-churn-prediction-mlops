# 🚀 Intelligence Client - Prédiction de Churn (MLOps)

Un système avancé de bout en bout (End-to-End) pour analyser, prédire et prévenir l'attrition client (Churn) en utilisant des algorithmes d'apprentissage automatique (XGBoost), une API robuste (FastAPI), une interface interactive (Streamlit), et un suivi de cycle de vie complet (MLflow & Docker).

---

## 🏗️ Architecture du Projet

Ce projet implémente une **Architecture MLOps** complète :
- **Data Science / Modélisation** : Entraînement d'un modèle XGBoost avec traitement du déséquilibre de classes via SMOTEENN (`model_pipeline.py`).
- **Suivi des Expériences (Tracking)** : MLflow intégré pour journaliser les hyperparamètres, les métriques (Accuracy, ROC-AUC) et sauvegarder les artefacts de modèles (`main.py`).
- **Backend API REST** : Un endpoint FastAPI exposant le modèle pré-entraîné pour traiter des requêtes de prédiction en temps réel (`app.py`).
- **Frontend Tableau de Bord** : Une interface utilisateur analytique développée sous Streamlit pour une utilisation simple via formulaire (`app_streamlit.py`).
- **Orchestration & Déploiement** : Un système prêt-à-l'emploi géré dynamiquement par un `Makefile` et packagé sous forme de conteneurs Docker.

---

## 📂 Structure du Répertoire principal

```bash
📦 mohamedali-jabri-4DS6-ml_project
 ┣ 📜 app.py               # API backend (FastAPI)
 ┣ 📜 app_streamlit.py     # Frontend interactif (Streamlit)
 ┣ 📜 main.py              # Point d'entrée du pipeline MLOps (Entraînement / Evaluation)
 ┣ 📜 model_pipeline.py    # Logique ML (Préparation, SMOTEENN, XGBoost)
 ┣ 📜 Makefile             # Couteau suisse pour l'automatisation (Make commands)
 ┣ 📜 Dockerfile           # Script de construction pour l'image Docker globale
 ┣ 📜 docker-compose.yml   # Orchestration des services
 ┣ 📜 requirements.txt     # Dépendances Python du projet
 ┣ 📜 churn-bigml-80.csv   # Dataset d'Entraînement
 ┗ 📜 churn-bigml-20.csv   # Dataset de Validation
```

---

## 🛠️ Pré-requis

- **Python** 3.9 ou supérieur.
- **Make** (inclus nativement sous Linux/Mac, via `choco install make` sous Windows).
- **Docker** et **Docker-Compose** (optionnels, recommandés pour un lancement isolé).

---

## 🚦 Guide de Démarrage Rapide (En local)

Toute la gestion locale est facilitée par notre fichier `Makefile`. 

### 1. Installation de l'environnement
Pour créer un environnement virtuel isolé (`venv`) et installer les dépendances automagiquement :
```bash
make install
```

### 2. Entraînement du Modèle & Suivi MLOps
Exécuter la pipeline compète (Préparation ➔ Entraînement avec XGBoost ➔ Évaluation ➔ Tracking MLflow) :
```bash
make mlflow-all
```
> *L'interface MLflow s'ouvrira (ou sera accessible) sur `http://localhost:5000` afin de comparer vos expériences !*

### 3. Lancement des Applications
Pour lancer l'**API (FastAPI)** :
```bash
make run-api
```
*(Disponible sur : http://localhost:8000/docs pour tester les routes OpenAPI)*

Pour lancer le **Tableau de Bord / UI métier (Streamlit)** :
```bash
make run-streamlit
```
*(Disponible sur : http://localhost:8501)*

---

## 🐳 Déploiement via DOCKER (Recommandé)

Vous pouvez packager et exécuter conjointement le Backend et le Frontend en **une seule commande** :

1. Construction et Lancement du système complet :
   ```bash
   make docker-all
   ```
2. Arrêt et suppression des conteneurs :
   ```bash
   make docker-stop
   ```

---

## 🥇 Assurance Qualité

Le projet inclut des normes de code et de sécurité :
- `make format` : Formate le code avec `Black`.
- `make security` : Vérifie les failles éventuelles de sécurité statique via `Bandit`.

---

## 🧑‍💻 Auteurs
- **Mohamed Ali JABRI** (4DS6)

---

## 📄 Licence
Ce projet est distribué à des fins académiques et de recherche. Libre de droits pour adaptation.
