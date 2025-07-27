# 🚢 FLNG Operations Analytics Platform - VERSION COMPLÈTE

## 📋 Vue d'ensemble

Cette plateforme d'analyse opérationnelle FLNG fournit une surveillance en temps réel des conditions météorologiques et océaniques pour optimiser la sécurité des opérations de transfert de GNL. Elle intègre plusieurs sources de données API réelles pour fournir des analyses précises et des prévisions opérationnelles.

## ✨ Fonctionnalités Principales

### 🌊 Données en Temps Réel
- **APIs Météo Marines**: Open-Meteo, StormGlass, JMA
- **Données AIS**: Surveillance du trafic maritime
- **Courants Océaniques**: Données Copernicus Marine
- **Conditions Atmosphériques**: Pression, visibilité, température

### 📊 Analyses Avancées
- **Scores de Sécurité**: Calculs basés sur les standards OCIMF MEG4
- **Fenêtres Opérationnelles**: Identification automatique des créneaux sûrs
- **Matrices de Risque**: Évaluation vent/vague/courant
- **Heatmaps Temporelles**: Patterns horaires, journaliers, mensuels

### 🎛️ Interface Interactive
- **Dashboard Streamlit**: Interface moderne et intuitive
- **Seuils Configurables**: Ajustement des limites de sécurité
- **Visualisations Dynamiques**: Graphiques Plotly interactifs
- **Alertes en Temps Réel**: Notifications de conditions critiques

## 🚀 Installation Rapide

### Option 1: Script de Lancement Automatique (Recommandé)

```bash
# 1. Cloner ou télécharger le projet
git clone <repository-url>
cd flng-operations-analytics

# 2. Lancer le script d'installation automatique
python launch_flng_app.py
```

Le script automatique va:
- ✅ Vérifier la version Python (3.8+ requis)
- 📦 Installer automatiquement toutes les dépendances
- 📁 Créer les dossiers nécessaires
- ⚙️ Configurer les fichiers API avec vos clés
- 🌐 Tester les connexions API
- 🚀 Lancer l'application Streamlit

### Option 2: Installation Manuelle

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Créer les dossiers
mkdir -p data/cache data/exports logs config

# 3. Configurer les APIs (voir section suivante)

# 4. Lancer l'application
streamlit run src/main.py
```

## 🔐 Configuration des APIs

### 1. Fichier de Configuration Principal

Créer `config/api_keys.yml` avec vos clés API:

```yaml
# Copernicus Marine Service (GRATUIT après inscription)
copernicus:
  username: "leodansand@gmail.com"
  password: "VOTRE_MOT_DE_PASSE"

# StormGlass.io (50 requêtes/jour gratuit)
stormglass:
  api_key: "VOTRE_API_KEY_1"
  daily_limit: 50

# Open-Meteo (GRATUIT, pas de clé requise)
open_meteo:
  base_url: "https://marine-api.open-meteo.com/v1/marine"

# AIS Stream (GRATUIT avec limites)
aisstream:
  api_key: "VOTRE_API_KEY_2"

# JMA (GRATUIT, pas de clé requise)
jma:
  base_url: "https://www.jma.go.jp/bosai/wave/"
```

### 2. Sources de Données Disponibles

| Source | Type | Coût | Données Fournies |
|--------|------|------|------------------|
| **Open-Meteo** | Météo Marine | GRATUIT | Vagues, houle, vent estimé |
| **StormGlass** | Météo Premium | 50 req/jour gratuit | Vent, vagues, courants, température |
| **Copernicus** | Océanographie | GRATUIT | Courants, température de mer, salinité |
| **AIS Stream** | Trafic Maritime | GRATUIT | Positions navires, types, vitesses |
| **JMA** | Météo Japon | GRATUIT | Conditions locales Japon |

## 🎯 Utilisation

### 1. Démarrage de l'Application

```bash
# Méthode recommandée
python launch_flng_app.py

# Ou directement
streamlit run src/main.py
```

L'application s'ouvre automatiquement dans votre navigateur à `http://localhost:8501`

### 2. Interface Utilisateur

#### 🏠 Page Principale
- **Conditions Actuelles**: Score de sécurité, vent, vagues, visibilité
- **Statut Opérationnel**: SAFE/CAUTION/RESTRICTED/SUSPENDED
- **Alertes**: Notifications automatiques des conditions critiques

#### 📊 Onglets d'Analyse

1. **🔥 Heatmaps**
   - Patterns horaires (heure vs jour de semaine)
   - Patterns journaliers (jour vs mois)
   - Patterns hebdomadaires (semaine vs année)

2. **📈 Analyse Scatter**
   - Corrélation vent/vague
   - Zones de sécurité
   - Distribution des scores

3. **⏰ Tendances Temporelles**
   - Fenêtres opérationnelles
   - Statistiques de disponibilité
   - Meilleures heures d'opération

4. **🔮 Prévisions**
   - Timeline des conditions futures
   - Scores de sécurité prévus
   - Fenêtres opérationnelles à venir

#### ⚙️ Configuration

- **Régions**: Tokyo Bay, Osaka Bay, Nagoya, etc.
- **Seuils de Sécurité**: Ajustables en temps réel
- **Sources de Données**: Réelles ou échantillons
- **Options d'Affichage**: Actualisation auto, debug

### 3. Interprétation des Résultats

#### Scores de Sécurité
- **90-100%**: 🟢 SAFE - Toutes opérations autorisées
- **60-80%**: 🟡 CAUTION - Surveillance renforcée
- **40-60%**: 🟠 RESTRICTED - Opérations limitées seulement
- **0-40%**: 🔴 SUSPENDED - Arrêt immédiat requis

#### Facteurs Limitants
- **Vent**: >25 m/s = Critique
- **Vagues**: >4 m = Critique  
- **Visibilité**: <1000 m = Problématique
- **Courants**: >2 nœuds = Surveillance requise

## 🏗️ Architecture Technique

### Structure du Projet
```
flng-operations-analytics/
├── 📁 src/
│   ├── 📁 data_collection/
│   │   ├── weather_api_fixed.py    # APIs météo corrigées
│   │   ├── ais_api.py             # Données AIS
│   │   └── ocean_api.py           # Données océaniques
│   ├── 📁 analysis/
│   │   ├── weather_window.py      # Analyse fenêtres météo
│   │   ├── risk_assessment.py     # Évaluation risques
│   │   └── statistics.py          # Statistiques avancées
│   ├── 📁 visualization/
│   │   ├── heatmaps.py           # Heatmaps avancées
│   │   ├── charts.py             # Graphiques
│   │   └── dashboard.py          # Interface dashboard
│   ├── 📁 utils/
│   │   ├── config_loader.py      # Chargement config
│   │   └── data_cache.py         # Cache données
│   └── main.py                   # Application principale
├── 📁 config/
│   ├── api_keys.yml              # Clés API
│   ├── safety_thresholds.yml     # Seuils sécurité
│   └── regions.yml               # Régions géographiques
├── 📁 data/
│   ├── 📁 cache/                 # Cache API
│   └── 📁 exports/               # Exports données
└── launch_flng_app.py            # Script lancement
```

### Modules Principaux

#### 🌐 Collection de Données (`data_collection/`)
- **MarineWeatherCollector**: Orchestrateur principal
- **OpenMeteoMarineAPI**: API gratuite météo marine
- **StormGlassAPI**: API premium avec données complètes
- **AISStreamClient**: Surveillance trafic maritime temps réel

#### 📊 Analyse (`analysis/`)
- **SafetyAnalyzer**: Calcul scores sécurité selon OCIMF
- **WeatherWindowAnalyzer**: Identification fenêtres opérationnelles
- **RiskAnalyzer**: Évaluation risques multi-paramètres

#### 🎨 Visualisation (`visualization/`)
- **HeatmapGenerator**: Heatmaps temporelles dynamiques
- **ChartGenerator**: Graphiques interactifs Plotly
- **Dashboard**: Interface utilisateur Streamlit

## 🔧 Personnalisation

### 1. Ajout de Nouvelles Régions
  
Modifier `config/regions.yml`:

```yaml
regions:
  nouvelle_region:
    name: "Nouvelle Région"
    coordinates:
      center: [latitude, longitude]
      boundary_box:
        north: lat_max
        south: lat_min
        east: lon_max
        west: lon_min
    protection_level: "protected"
```

### 2. Modification des Seuils de Sécurité

Ajuster `config/safety_thresholds.yml`:

```yaml
wind_speed:
  normal: 12.0      # m/s
  caution: 18.0
  critical: 23.0

wave_height:
  normal: 1.8       # mètres
  caution: 2.5
  critical: 3.5
```

### 3. Intégration de Nouvelles APIs

Créer une nouvelle classe héritant de `MarineWeatherAPI`:

```python
class NouvellAPI(MarineWeatherAPI):
    def __init__(self, api_config):
        super().__init__(api_config)
    
    async def fetch_data(self, lat, lon, start_time, end_time):
        # Implémentation spécifique
        pass
```

## 🛠️ Dépannage

### Problèmes Courants

#### 1. Erreurs d'Installation
```bash
# Si pip échoue
python -m pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt

# Si problème avec certains packages
pip install streamlit pandas plotly numpy aiohttp
```

#### 2. Erreurs de Connexion API
- ✅ Vérifier les clés API dans `config/api_keys.yml`
- ✅ Tester la connexion internet
- ✅ Vérifier les quotas API (StormGlass: 50/jour)
- ✅ Utiliser les données d'échantillon si APIs indisponibles

#### 3. Problèmes de Performance
```python
# Réduire la période de données
hours_back = 12  # Au lieu de 48

# Limiter les sources API
sources = ['open_meteo']  # Utiliser seulement l'API gratuite

# Vider le cache
rm -rf data/cache/*
```

#### 4. Erreurs Streamlit
```bash
# Redémarrer avec cache vidé
streamlit run src/main.py --server.runOnSave=true

# Vérifier les ports
netstat -tulpn | grep 8501
```

### Logs et Debug

Activer le mode debug dans l'interface:
- ☑️ Cocher "Show Debug Info" dans la sidebar
- 📊 Voir les informations détaillées des données
- 🔍 Analyser les problèmes de qualité des données

## 📈 Optimisations Avancées

### 1. Cache Intelligent
```python
# Cache automatique des données API
@st.cache_data(ttl=300)  # 5 minutes
def load_weather_data():
    # Données mises en cache automatiquement
```

### 2. Requêtes Asynchrones
```python
# Collecte parallèle multi-sources
tasks = [
    api1.fetch_data(lat, lon, start, end),
    api2.fetch_data(lat, lon, start, end),
    api3.fetch_data(lat, lon, start, end)
]
results = await asyncio.gather(*tasks)
```

### 3. Rate Limiting Intelligent
```python
# Respect automatique des limites API
await self._rate_limit_wait()  # Attente automatique
```

## 🤝 Contribution

### Structure de Développement
1. **Fork** le repository
2. **Créer** une branche feature
3. **Développer** avec tests
4. **Tester** avec données réelles
5. **Soumettre** une pull request

### Standards de Code
- 📝 Documentation docstrings
- 🧪 Tests unitaires dans `tests/`
- 🎨 Style PEP8
- 🔍 Type hints recommandés

## 📄 Licence

MIT License - Voir `LICENSE` pour détails complets.

## 🆘 Support

### Ressources
- 📖 Documentation technique dans `/docs`
- 🧪 Tests d'exemple dans `/tests`
- 🌐 APIs documentation:
  - [Open-Meteo Marine API](https://open-meteo.com/en/docs/marine-weather-api)
  - [StormGlass.io](https://docs.stormglass.io/)
  - [AIS Stream](https://aisstream.io/documentation)

### Contact
- 📧 Issues GitHub pour bugs et features
- 💬 Discussions pour questions générales
- 📚 Wiki pour documentation communautaire

## 🎯 Roadmap Future

### Version 2.1 (Prochaine)
- 🤖 Machine Learning pour prédictions
- 📱 Interface mobile responsive
- 🔔 Système d'alertes email/SMS
- 📊 Exports PDF des rapports

### Version 2.2
- 🗺️ Intégration cartes interactives
- 🛰️ Données satellite météo
- 📈 Analyses prédictives avancées
- 🔄 API RESTful pour intégrations

---

**🚢 Pour des opérations FLNG sûres et efficaces - Version 2.0 Complète**

*⚠️ Attention: Cette plateforme est conçue pour l'aide à la décision. Toujours consulter le personnel maritime qualifié pour les opérations réelles.*