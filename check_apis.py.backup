#!/usr/bin/env python3
"""
Vérification Simple des APIs FLNG
Version ultra-simple pour vérifier que tout fonctionne
"""

import requests
import yaml
import os
import json
from datetime import datetime

def check_config():
    """Vérifie si le fichier de config existe"""
    if os.path.exists("config/api_keys.yml"):
        try:
            with open("config/api_keys.yml", 'r') as f:
                config = yaml.safe_load(f)
            return config
        except:
            return None
    return None

def main():
    print("🔍 Vérification Simple des APIs FLNG")
    print("=" * 40)
    
    # 1. Vérifier config
    print("1. Configuration...", end=" ")
    config = check_config()
    if config:
        print("✅")
    else:
        print("❌ Manque config/api_keys.yml")
        return
    
    # 2. Test Open-Meteo (gratuit)
    print("2. Open-Meteo...", end=" ")
    try:
        url = "https://marine-api.open-meteo.com/v1/marine"
        params = {'latitude': 35.5, 'longitude': 139.8, 'hourly': 'wave_height', 'forecast_days': 1}
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200 and 'hourly' in response.json():
            print("✅")
            open_meteo_ok = True
        else:
            print("❌")
            open_meteo_ok = False
    except:
        print("❌")
        open_meteo_ok = False
    
    # 3. Test StormGlass
    print("3. StormGlass...", end=" ")
    if config.get('stormglass', {}).get('api_key'):
        try:
            url = "https://api.stormglass.io/v2/weather/point"
            headers = {'Authorization': config['stormglass']['api_key']}
            params = {
                'lat': 35.5, 'lng': 139.8, 'params': 'waveHeight',
                'start': int(datetime.now().timestamp()),
                'end': int(datetime.now().timestamp()) + 3600
            }
            response = requests.get(url, headers=headers, params=params, timeout=10)
            if response.status_code == 200:
                print("✅")
                stormglass_ok = True
            elif response.status_code == 402:
                print("⚠️ Quota")
                stormglass_ok = False
            else:
                print("❌")
                stormglass_ok = False
        except:
            print("❌")
            stormglass_ok = False
    else:
        print("❌ Pas de clé")
        stormglass_ok = False
    
    # 4. Test JMA
    print("4. JMA Japan...", end=" ")
    try:
        response = requests.get("https://www.jma.go.jp/bosai/common/const/area.json", timeout=10)
        if response.status_code == 200:
            print("✅")
            jma_ok = True
        else:
            print("❌")
            jma_ok = False
    except:
        print("❌")
        jma_ok = False
    
    # 5. Test AIS Stream
    print("5. AIS Stream (WebSocket)...", end=" ")
    # Note: Test page principale car REST endpoints peuvent être indisponibles
    if config.get('aisstream', {}).get('api_key'):
        try:
            headers = {'Authorization': f"Bearer {config['aisstream']['api_key']}"}
            response = requests.get("https://stream.aisstream.io/v0/info", headers=headers, timeout=10)
            if response.status_code == 200:
                print("✅")
                ais_ok = True
            else:
                print("❌")
                ais_ok = False
        except:
            print("❌")
            ais_ok = False
    else:
        print("❌ Pas de clé")
        ais_ok = False
    
    # Résumé
    working_apis = sum([open_meteo_ok, stormglass_ok, jma_ok, ais_ok])
    
    print(f"\n📊 Résultat: {working_apis}/4 APIs fonctionnelles")
    
    if working_apis >= 3:
        print("🎉 Parfait! Toutes les APIs principales marchent")
        print("▶️  Lancer: python launch_flng_app.py")
    elif working_apis >= 1:
        print("👍 Bien! Au moins une API fonctionne")
        print("▶️  Lancer: streamlit run src/main.py")
        if not open_meteo_ok:
            print("⚠️  Open-Meteo ne marche pas - vérifier internet")
    else:
        print("🚨 Aucune API ne marche")
        print("🔧 Solutions:")
        print("   1. Vérifier connexion internet")
        print("   2. Vérifier config/api_keys.yml")
        print("   3. Utiliser mode 'sample data'")
    
    print(f"\n🔧 Test détaillé: python test_api_connections.py")

if __name__ == "__main__":
    main()