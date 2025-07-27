#!/usr/bin/env python3
"""
Test Rapide des APIs - 30 secondes
Version express pour validation rapide des connexions
"""

import asyncio
import aiohttp
import yaml
import os
from datetime import datetime

async def quick_test():
    """Test rapide de toutes les APIs"""
    
    print("⚡ FLNG Analytics - Test Rapide APIs (30s)")
    print("=" * 45)
    
    # Charger config
    try:
        with open("config/api_keys.yml", 'r') as f:
            config = yaml.safe_load(f)
        print("✅ Configuration chargée")
    except:
        print("❌ Pas de config/api_keys.yml")
        return
    
    results = {}
    
    # Test 1: Open-Meteo (gratuit)
    print("\n🌊 Open-Meteo Marine...", end=" ")
    try:
        async with aiohttp.ClientSession() as session:
            url = "https://marine-api.open-meteo.com/v1/marine"
            params = {'latitude': 35.5, 'longitude': 139.8, 'hourly': 'wave_height', 'forecast_days': 1}
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    data = await response.json()
                    if 'hourly' in data:
                        print("✅ OK")
                        results['open_meteo'] = True
                    else:
                        print("⚠️ Pas de données")
                        results['open_meteo'] = False
                else:
                    print(f"❌ HTTP {response.status}")
                    results['open_meteo'] = False
    except:
        print("❌ Erreur")
        results['open_meteo'] = False
    
    # Test 2: StormGlass (premium)
    print("⛈️ StormGlass...", end=" ")
    if config.get('stormglass', {}).get('api_key'):
        try:
            async with aiohttp.ClientSession() as session:
                url = "https://api.stormglass.io/v2/weather/point"
                headers = {'Authorization': config['stormglass']['api_key']}
                params = {
                    'lat': 35.5, 'lng': 139.8, 'params': 'waveHeight',
                    'start': int((datetime.now()).timestamp()),
                    'end': int((datetime.now()).timestamp()) + 3600
                }
                async with session.get(url, headers=headers, params=params, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    if response.status == 200:
                        print("✅ OK")
                        results['stormglass'] = True
                    elif response.status == 401:
                        print("❌ Clé invalide")
                        results['stormglass'] = False
                    elif response.status == 402:
                        print("⚠️ Quota dépassé")
                        results['stormglass'] = False
                    else:
                        print(f"❌ HTTP {response.status}")
                        results['stormglass'] = False
        except:
            print("❌ Erreur")
            results['stormglass'] = False
    else:
        print("❌ Pas de clé")
        results['stormglass'] = False
    
    # Test 3: JMA Japan
    print("🇯🇵 JMA Japan...", end=" ")
    try:
        async with aiohttp.ClientSession() as session:
            url = "https://www.jma.go.jp/bosai/common/const/area.json"
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    print("✅ OK")
                    results['jma'] = True
                else:
                    print(f"❌ HTTP {response.status}")
                    results['jma'] = False
    except:
        print("❌ Erreur")
        results['jma'] = False
    
    # Test 4: AIS Stream
    print("🚢 AIS Stream...", end=" ")
    if config.get('aisstream', {}).get('api_key'):
        try:
            async with aiohttp.ClientSession() as session:
                url = "https://aisstream.io"
                headers = {'Authorization': f"Bearer {config['aisstream']['api_key']}"}
                async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    if response.status == 200:
                        print("✅ OK")
                        results['aisstream'] = True
                    elif response.status == 401:
                        print("❌ Clé invalide")
                        results['aisstream'] = False
                    else:
                        print(f"❌ HTTP {response.status}")
                        results['aisstream'] = False
        except:
            print("❌ Erreur")
            results['aisstream'] = False
    else:
        print("❌ Pas de clé")
        results['aisstream'] = False
    
    # Test 5: Copernicus
    print("🌊 Copernicus...", end=" ")
    try:
        async with aiohttp.ClientSession() as session:
            url = "https://marine.copernicus.eu"
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    print("✅ Service accessible")
                    results['copernicus'] = True
                else:
                    print(f"❌ HTTP {response.status}")
                    results['copernicus'] = False
    except:
        print("❌ Erreur")
        results['copernicus'] = False
    
    # Résumé
    working = sum(results.values())
    total = len(results)
    
    print(f"\n📊 RÉSUMÉ: {working}/{total} APIs fonctionnelles ({working/total*100:.0f}%)")
    
    if working >= 4:
        print("🎉 Excellent! Prêt pour l'application complète")
        print("🚀 Lancer: python launch_flng_app.py")
    elif working >= 2:
        print("👍 Bien! APIs principales fonctionnelles")
        print("🚀 Lancer: streamlit run src/main.py")
    elif working >= 1:
        print("⚠️ Partiel - Au moins une API fonctionne")
        print("💡 Décocher 'Use Real API Data' si problème")
    else:
        print("🚨 Aucune API - Utiliser données d'exemple")
        print("💡 Vérifier connexion internet et clés API")
    
    print(f"\n🔧 Test détaillé: python test_api_connections.py")

if __name__ == "__main__":
    asyncio.run(quick_test())