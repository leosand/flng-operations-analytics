# 🚢 FLNG Operations Analytics Platform

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

Plateforme Python d'analyse opérationnelle pour les plateformes **FLNG** (Floating Liquefied Natural Gas) : elle détermine les **fenêtres météo optimales** pour les opérations d'amarrage et de transfert de GNL des navires méthaniers, en combinant données météo marines en temps réel, trafic maritime (AIS) et calculs de sécurité basés sur les standards **OCIMF**.

L'application agrège plusieurs sources de données API, calcule des **scores de sécurité** en continu et fournit un **dashboard Streamlit interactif** avec heatmaps, tendances temporelles et prévisions pour les baies japonaises (Tokyo Bay, Osaka Bay, Nagoya, Yokohama, Kobe).

## ✨ Key Features

- 🌊 **Données météo marines en temps réel** — intégration des APIs Open-Meteo, StormGlass et JMA (conditions japonaises), avec courants océaniques et conditions atmosphériques.
- 🚢 **Surveillance du trafic maritime (AIS)** — collecte et suivi des positions des navires via flux AIS (WebSocket).
- 🛡️ **Scores de sécurité OCIMF** — évaluation continue vent / vagues / visibilité / courants, avec statuts `SAFE`, `CAUTION`, `RESTRICTED` et `SUSPENDED`.
- ⏰ **Fenêtres opérationnelles** — identification automatique des créneaux sûrs pour les opérations de transfert de GNL.
- 📊 **Analyses avancées** — heatmaps temporelles (horaires, journalières, hebdomadaires), corrélations vent/vagues, tendances et prévisions.
- 🗺️ **Multi-régions** — baies du Japon configurables via `config/regions.yml`.
- 🎛️ **Dashboard Streamlit interactif** — seuils de sécurité ajustables, auto-refresh (5 min), mode debug et export de données.
- 📦 **Déploiement conteneurisé** — Dockerfile et `docker-compose.yml` prêts à l'emploi.

## 🛠 Technical Stack

| Couche | Technologies |
|---|---|
| Langage | Python 3.8+ (image Docker `python:3.11-slim`) |
| Interface | Streamlit, streamlit-option-menu |
| Traitement de données | pandas, numpy, scipy, scikit-learn, statsmodels |
| Visualisation | plotly, folium, matplotlib, seaborn |
| APIs & réseau | aiohttp, requests, websockets (AIS), asyncio-throttle |
| Stockage & export | pyarrow (Parquet), openpyxl, xlsxwriter |
| Configuration | PyYAML, python-dotenv |
| Géospatial | geopy, Shapely |
| Tests | pytest |
| Déploiement | Docker, docker-compose |

## 🚀 Getting Started

### Prérequis

- Python 3.8+ (ou Docker)
- Connexion internet (données API)

### Option 1 — Lancement automatique (recommandé)

```bash
python launch_flng_app.py
```

Le script installe les dépendances, crée les dossiers nécessaires, configure les APIs, teste les connexions puis lance l'application.

### Option 2 — Installation manuelle

```bash
# 1. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Configurer les APIs (copier le modèle fourni)
cp config/api_keys.example.yml config/api_keys.yml

# 4. Lancer l'application
streamlit run src/main.py
```

L'application est accessible sur **http://localhost:8501**.

### Option 3 — Docker

```bash
docker compose up --build
```

## 📁 Structure du projet

```
├── src/
│   ├── main.py                 # Point d'entrée Streamlit
│   ├── data_collection/        # APIs météo, océan et AIS
│   ├── analysis/               # Scores de sécurité, fenêtres météo, risque
│   ├── visualization/          # Dashboard, heatmaps, graphiques
│   └── utils/                  # Config, cache de données
├── config/                     # api_keys.example.yml, regions.yml, safety_thresholds.yml
├── tests/                      # Tests pytest
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## 📚 Documentation

- [QUICK_START.md](QUICK_START.md) — guide de démarrage rapide (installation, premiers pas, résolution de problèmes)
- [API_TESTING_GUIDE.md](API_TESTING_GUIDE.md) — scripts de test et validation des connexions API
- [README_COMPLETE.md](README_COMPLETE.md) — documentation complète du projet

## 📝 License

Distribué sous licence [MIT](LICENSE). Copyright (c) 2024 FLNG Operations Analytics Platform Contributors.
