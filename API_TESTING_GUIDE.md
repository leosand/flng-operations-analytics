# 🧪 Guide de Test des APIs - FLNG Operations Analytics

## 📋 Vue d'Ensemble

Ce guide explique comment tester et valider toutes les connexions API utilisées dans votre système FLNG Operations Analytics.

## 🎯 Scripts de Test Disponibles

### 1. 🚀 **Test Ultra-Rapide (10 secondes)**
```bash
python check_apis.py
```
- ✅ Vérification basique de toutes les APIs
- 📊 Résumé simple et clair
- 💡 Recommandations d'action immédiate

### 2. ⚡ **Test Rapide (30 secondes)**
```bash
python quick_api_test.py
```
- 🔍 Test plus détaillé de chaque API
- 📈 Pourcentage de succès
- 🎯 Recommandations spécifiques

### 3. 🔬 **Test Complet (2-3 minutes)**
```bash
python test_api_connections.py
```
- 📊 Test exhaustif avec données d'exemple
- 🌐 Test WebSocket AIS
- 📋 Rapport détaillé complet
- 🛠️ Solutions pour chaque problème

## 🔑 APIs Testées

| API | Type | Coût | Données |
|-----|------|------|---------|
| **Open-Meteo** | Marine | GRATUIT | Vagues, houle, vent |
| **StormGlass** | Premium | 50 req/jour gratuit | Données complètes |
| **JMA** | Météo Japon | GRATUIT | Conditions locales |
| **AIS Stream** | Maritime | GRATUIT limité | Trafic navires |
| **Copernicus** | Océano | GRATUIT | Courants, température |

## 📖 Comment Interpréter les Résultats

### ✅ **Statuts de Succès**
- `✅ OK` - API fonctionne parfaitement
- `🟢 Service accessible` - Service disponible
- `⚠️ Quota` - Limite atteinte mais API valide

### ❌ **Statuts d'Erreur**
- `❌ Pas de clé` - Clé API manquante dans config
- `❌ Clé invalide` - Clé API incorrecte
- `❌ HTTP XXX` - Erreur serveur
- `❌ Erreur` - Problème de connexion

### 🎯 **Actions Recommandées**

#### **4/4 APIs fonctionnelles** 🎉
```bash
# Lancement complet
python launch_flng_app.py
```

#### **2-3/4 APIs fonctionnelles** 👍
```bash
# Lancement standard
streamlit run src/main.py
# Cocher "Use Real API Data"
```

#### **1/4 API fonctionnelle** ⚠️
```bash
# Lancement avec données mixtes
streamlit run src/main.py
# Décocher "Use Real API Data" si problèmes
```

#### **0/4 APIs fonctionnelles** 🚨
```bash
# Mode données d'exemple
streamlit run src/main.py
# Décocher "Use Real API Data"
```

## 🔧 Résolution des Problèmes

### **Open-Meteo ne marche pas**
```bash
# Vérifier connexion internet
ping 8.8.8.8

# Test manuel
curl "https://marine-api.open-meteo.com/v1/marine?latitude=35.5&longitude=139.8&hourly=wave_height&forecast_days=1"
```

### **StormGlass - Erreur d'authentification**
1. Vérifier la clé dans `config/api_keys.yml`
2. Vérifier format: `VOTRE_API_KEY_1...`
3. Compte actif sur https://stormglass.io

### **StormGlass - Quota dépassé**
- ⏰ Attendre 24h pour renouvellement
- 📊 50 requêtes/jour sur plan gratuit
- 💰 Upgrade pour plus de requêtes

### **AIS Stream - Erreur d'authentification**
1. Vérifier la clé dans `config/api_keys.yml`
2. Format: `VOTRE_API_KEY_2...`
3. Compte actif sur https://aisstream.io

### **Copernicus - Service inaccessible**
- 🌐 Service parfois lent
- 📚 Nécessite client Python spécialisé pour auth complète
- 🔄 Réessayer plus tard

## 📊 Exemples de Sortie

### **✅ Test Réussi (check_apis.py)**
```
🔍 Vérification Simple des APIs FLNG
========================================
1. Configuration... ✅
2. Open-Meteo... ✅
3. StormGlass... ✅
4. JMA Japan... ✅
5. AIS Stream... ✅

📊 Résultat: 4/4 APIs fonctionnelles
🎉 Parfait! Toutes les APIs principales marchent
▶️  Lancer: python launch_flng_app.py
```

### **⚠️ Test Partiel (quick_api_test.py)**
```
⚡ FLNG Analytics - Test Rapide APIs (30s)
=============================================
✅ Configuration chargée

🌊 Open-Meteo Marine... ✅ OK
⛈️ StormGlass... ⚠️ Quota dépassé
🇯🇵 JMA Japan... ✅ OK
🚢 AIS Stream... ❌ Clé invalide
🌊 Copernicus... ✅ Service accessible

📊 RÉSUMÉ: 3/5 APIs fonctionnelles (60%)
👍 Bien! APIs principales fonctionnelles
🚀 Lancer: streamlit run src/main.py
```

### **📋 Test Détaillé (test_api_connections.py)**
```
🚢 FLNG Operations Analytics - Test de Connexions API
============================================================
📅 Date: 2024-01-15 14:30:22
🌍 Coordonnées test: 35.5, 139.8

🌊 Test Open-Meteo Marine API...
----------------------------------------
📡 Envoi requête Open-Meteo...
📊 Status HTTP: 200
✅ Connexion réussie!
📈 Points de données: 24
🌊 Exemple hauteur vague: 1.2 m
💨 Exemple vague de vent: 0.8 m

⛈️ Test StormGlass API...
----------------------------------------
📡 Envoi requête StormGlass...
🔑 Clé API: VOTRE_API_KEY_1...
📊 Status HTTP: 200
✅ Connexion réussie!
📈 Points temporels: 1
🌊 Hauteur vague: 1.45 m
💨 Vitesse vent: 8.2 m/s
🌡️ Temp. eau: 16.3°C

[... résultats détaillés pour chaque API ...]

============================================================
📊 RÉSUMÉ DES TESTS DE CONNEXION API
============================================================

🎯 Résultats Globaux:
   Total APIs testées: 5
   APIs fonctionnelles: 4
   Taux de succès: 80.0%

📋 Détail par API:
   ✅ OPEN_METEO: SUCCESS
      📈 Points de données: 24
      📊 wave_height: 1.2
      📊 wind_wave_height: 0.8
   
   ✅ STORMGLASS: SUCCESS
      📈 Points de données: 1
      📊 wave_height: 1.45
      📊 wind_speed: 8.2
   
   ✅ JMA: SUCCESS
      📈 Endpoints fonctionnels: 2/3
   
   🚫 AISSTREAM: AUTH_ERROR
      🔧 Action: Vérifier clés API dans config/api_keys.yml
   
   🟢 COPERNICUS: SERVICE_AVAILABLE

🚀 Recommandations:
   👍 Bon! La plupart des APIs fonctionnent
   🔧 Corriger les APIs manquantes si besoin
   📊 Application utilisera les données disponibles
```

## 🛠️ Maintenance des Tests

### **Lancer Tests Automatiquement**
```bash
# Test quotidien
python check_apis.py

# Test hebdomadaire complet
python test_api_connections.py > api_status_$(date +%Y%m%d).log
```

### **Monitoring Continu**
```bash
# Script de monitoring (Linux/Mac)
#!/bin/bash
while true; do
    python check_apis.py
    sleep 3600  # Test chaque heure
done
```

## 📞 Support

### **Si Tous les Tests Échouent**
1. 🌐 Vérifier connexion internet
2. 🔥 Vérifier pare-feu/proxy
3. 📁 Vérifier `config/api_keys.yml` existe
4. 🔄 Redémarrer et réessayer

### **Si APIs Spécifiques Échouent**
1. 🔑 Vérifier clés API dans config
2. 💰 Vérifier quotas (StormGlass: 50/jour)
3. 📧 Vérifier emails des services pour alertes
4. 🌐 Tester depuis navigateur web

### **Contacts Support**
- **Open-Meteo**: https://open-meteo.com/en/docs
- **StormGlass**: https://docs.stormglass.io/
- **AIS Stream**: https://aisstream.io/documentation
- **JMA**: https://www.jma.go.jp/jma/en/

---

## 🎯 TL;DR - Utilisation Rapide

```bash
# Test express
python check_apis.py

# Si tout marche
python launch_flng_app.py

# Si problèmes
streamlit run src/main.py
# + décocher "Use Real API Data"
```

**✅ Avec ces tests, vous savez exactement quelles APIs fonctionnent !**