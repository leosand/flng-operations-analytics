# 🚀 FLNG Operations Analytics - Démarrage Rapide

## ⚡ Installation Express (5 minutes)

### Prérequis
- 🐍 Python 3.8+ installé
- 🌐 Connexion internet
- 💻 Terminal/Command Prompt

### Option 1: Lancement Automatique (Recommandé)

```bash
# 1. Télécharger le projet et naviguer dans le dossier
cd flng-operations-analytics

# 2. Lancer le script magique ✨
python launch_flng_app.py
```

**C'est tout !** Le script va automatiquement :
- ✅ Installer toutes les dépendances
- 📁 Créer les dossiers nécessaires  
- ⚙️ Configurer les APIs avec vos clés
- 🧪 Tester les connexions
- 🚀 Lancer l'application

### Option 2: Installation Manuelle

```bash
# 1. Installer les dépendances
pip install streamlit pandas numpy plotly aiohttp pyyaml

# 2. Copier le fichier de configuration API
cp config/api_keys.example.yml config/api_keys.yml

# 3. Lancer l'application
streamlit run src/main.py
```

## 🌐 Accès à l'Application

L'application s'ouvre automatiquement dans votre navigateur à :
**http://localhost:8501**

Si ce n'est pas le cas, ouvrez manuellement cette adresse.

## 🎯 Première Utilisation

### 1. Vérifier les Sources de Données
Dans la sidebar gauche :
- ☑️ Cocher "Use Real API Data" pour les données réelles
- ☐ Décocher pour utiliser des données d'exemple

### 2. Sélectionner une Région
Choisir parmi :
- 🏙️ Tokyo Bay
- 🌊 Osaka Bay  
- ⛵ Nagoya
- 🚢 Yokohama
- 🏭 Kobe

### 3. Explorer les Analyses

#### 📊 Conditions Actuelles
- **Score de Sécurité** : 0-100% (plus élevé = plus sûr)
- **Statut** : SAFE 🟢 / CAUTION 🟡 / RESTRICTED 🟠 / SUSPENDED 🔴
- **Paramètres** : Vent, vagues, visibilité, courants

#### 🔥 Heatmaps
- **Hourly** : Patterns par heure et jour de semaine
- **Daily** : Patterns par jour et mois
- **Weekly** : Patterns annuels

#### 📈 Scatter Analysis
- Corrélation vent/vague avec zones de sécurité
- Points colorés par score de sécurité

#### ⏰ Temporal Trends
- Fenêtres opérationnelles identifiées
- Statistiques de disponibilité
- Meilleures heures pour opérations

#### 🔮 Forecast
- Prévisions des conditions
- Timeline des scores de sécurité

## ⚙️ Configuration Rapide

### Ajuster les Seuils de Sécurité
Dans la sidebar, section "Safety Thresholds" :

```
🌪️ Vent:
- Normal: 15 m/s
- Caution: 20 m/s  
- Critical: 25 m/s

🌊 Vagues:
- Normal: 2.0 m
- Caution: 3.0 m
- Critical: 4.0 m
```

### Sources de Données Disponibles

| API | Status | Données |
|-----|---------|---------|
| **Open-Meteo** | 🟢 Gratuit | Vagues, houle, vent estimé |
| **StormGlass** | 🟡 50 req/jour gratuit | Vent, vagues, courants complets |
| **JMA** | 🟢 Gratuit | Conditions locales Japon |
| **AIS Stream** | 🟡 Limité gratuit | Trafic maritime |

## 🔧 Résolution Problèmes Rapide

### ❌ L'application ne se lance pas
```bash
# Vérifier Python
python --version  # Doit être 3.8+

# Réinstaller Streamlit
pip install --upgrade streamlit

# Lancer directement
python -m streamlit run src/main.py
```

### 🌐 Pas de données API
- ✅ Vérifier connexion internet
- ✅ Décocher "Use Real API Data" pour utiliser les échantillons
- ✅ Vérifier les quotas API (StormGlass: 50/jour)

### 🐌 Application lente
```bash
# Réduire les données
# Dans la sidebar: Hours of Historical Data = 6

# Vider le cache
rm -rf data/cache/*
```

### 🚪 Port 8501 occupé
```bash
# Utiliser un autre port
streamlit run src/main.py --server.port=8502
```

## 📚 Comprendre les Résultats

### Scores de Sécurité
- **90-100%** : 🟢 **SAFE** - Toutes opérations OK
- **60-80%** : 🟡 **CAUTION** - Surveillance renforcée  
- **40-60%** : 🟠 **RESTRICTED** - Opérations limitées
- **0-40%** : 🔴 **SUSPENDED** - Arrêt immédiat

### Facteurs Limitants
- **Vent >25 m/s** : Critique 🚨
- **Vagues >4m** : Critique 🚨
- **Visibilité <1km** : Problématique ⚠️
- **Courants >2 kt** : Surveillance 👀

### Recommandations Automatiques
L'application génère des recommandations spécifiques :
- 🌪️ Monitoring des lignes d'amarrage
- ⬇️ Réduction des taux de chargement  
- 📡 Surveillance radar renforcée
- 🎯 Activation du positionnement dynamique

## 🎛️ Fonctionnalités Avancées

### Auto-Refresh
☑️ Cocher "Auto Refresh (5 min)" pour mise à jour automatique

### Mode Debug
☑️ Cocher "Show Debug Info" pour voir :
- Détails des données
- Sources utilisées
- Problèmes de qualité

### Export de Données
Les données sont automatiquement sauvées dans `data/cache/` au format Parquet

## 🆘 Support Rapide

### Tests de Diagnostic
```bash
# Tester les APIs
python test_real_apis.py

# Tester l'analyse
python src/analysis/weather_window_fixed.py
```

### Fichiers Importants
- `config/api_keys.yml` : Configuration des APIs
- `data/cache/` : Cache des données
- `logs/` : Logs d'erreurs

### En Cas de Problème
1. 🔄 Redémarrer l'application
2. 🗑️ Vider le cache : `rm -rf data/cache/*`
3. 📊 Utiliser les données d'exemple
4. 📋 Vérifier les logs

---

## 🎯 Prêt à Commencer !

```bash
python launch_flng_app.py
```

L'application s'ouvre automatiquement dans votre navigateur.

**Bon Monitoring ! ⚓**

---

*💡 Astuce : Gardez ce guide ouvert dans un onglet pendant votre première utilisation.*