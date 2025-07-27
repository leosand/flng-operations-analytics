#!/usr/bin/env python3
"""
FLNG Operations Analytics - Testeur de Connexions API Complet
Teste toutes les APIs utilisées dans le système et confirme leur fonctionnement
"""

import asyncio
import aiohttp
import requests
import json
import yaml
import os
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path
import sys
import base64
import websockets
import time

class APIConnectionTester:
    """Testeur complet de toutes les connexions API"""
    
    def __init__(self):
        self.config = self._load_config()
        self.results = {}
        self.test_coordinates = {
            'lat': 35.5,  # Tokyo Bay
            'lon': 139.8
        }
        self.session = None
    
    def _load_config(self):
        """Charge la configuration des APIs"""
        config_file = "config/api_keys.yml"
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r') as f:
                    return yaml.safe_load(f)
            except Exception as e:
                print(f"❌ Erreur lecture config: {e}")
                return {}
        else:
            print(f"❌ Fichier config non trouvé: {config_file}")
            return {}
    
    def print_header(self):
        """Affiche l'en-tête du test"""
        print("🚢 FLNG Operations Analytics - Test de Connexions API")
        print("=" * 60)
        print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"🌍 Coordonnées test: {self.test_coordinates['lat']}, {self.test_coordinates['lon']}")
        print("=" * 60)
    
    async def test_open_meteo_marine(self):
        """Test Open-Meteo Marine API (gratuit)"""
        print("\n🌊 Test Open-Meteo Marine API...")
        print("-" * 40)
        
        url = "https://marine-api.open-meteo.com/v1/marine"
        params = {
            'latitude': self.test_coordinates['lat'],
            'longitude': self.test_coordinates['lon'],
            'hourly': ['wave_height', 'wave_direction', 'wave_period', 'wind_wave_height'],
            'timezone': 'auto',
            'forecast_days': 1
        }
        
        try:
            print("📡 Envoi requête Open-Meteo...")
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as response:
                    print(f"📊 Status HTTP: {response.status}")
                    
                    if response.status == 200:
                        data = await response.json()
                        
                        if 'hourly' in data and data['hourly']:
                            hourly = data['hourly']
                            time_points = len(hourly.get('time', []))
                            
                            # Données d'exemple
                            sample_wave = hourly.get('wave_height', [None])[0]
                            sample_wind_wave = hourly.get('wind_wave_height', [None])[0]
                            
                            print(f"✅ Connexion réussie!")
                            print(f"📈 Points de données: {time_points}")
                            print(f"🌊 Exemple hauteur vague: {sample_wave} m")
                            print(f"💨 Exemple vague de vent: {sample_wind_wave} m")
                            
                            self.results['open_meteo'] = {
                                'status': 'SUCCESS',
                                'data_points': time_points,
                                'sample_data': {
                                    'wave_height': sample_wave,
                                    'wind_wave_height': sample_wind_wave
                                }
                            }
                            return True
                        else:
                            print("⚠️ Pas de données hourly dans la réponse")
                            self.results['open_meteo'] = {'status': 'NO_DATA'}
                            return False
                    else:
                        print(f"❌ Erreur HTTP: {response.status}")
                        self.results['open_meteo'] = {'status': 'HTTP_ERROR', 'code': response.status}
                        return False
        
        except asyncio.TimeoutError:
            print("❌ Timeout de connexion")
            self.results['open_meteo'] = {'status': 'TIMEOUT'}
            return False
        except Exception as e:
            print(f"❌ Erreur: {e}")
            self.results['open_meteo'] = {'status': 'ERROR', 'message': str(e)}
            return False
    
    async def test_stormglass_api(self):
        """Test StormGlass API (premium)"""
        print("\n⛈️ Test StormGlass API...")
        print("-" * 40)
        
        if 'stormglass' not in self.config or not self.config['stormglass'].get('api_key'):
            print("❌ Clé API StormGlass non configurée")
            self.results['stormglass'] = {'status': 'NO_API_KEY'}
            return False
        
        url = "https://api.stormglass.io/v2/weather/point"
        headers = {
            'Authorization': self.config['stormglass']['api_key'],
            'User-Agent': 'FLNG-Analytics/1.0'
        }
        
        # Période de test (dernière heure)
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=1)
        
        params = {
            'lat': self.test_coordinates['lat'],
            'lng': self.test_coordinates['lon'],
            'params': 'waveHeight,windSpeed,waterTemperature,currentSpeed',
            'source': 'noaa',
            'start': int(start_time.timestamp()),
            'end': int(end_time.timestamp())
        }
        
        try:
            print("📡 Envoi requête StormGlass...")
            print(f"🔑 Clé API: {self.config['stormglass']['api_key'][:20]}...")
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params, 
                                     timeout=aiohttp.ClientTimeout(total=30)) as response:
                    print(f"📊 Status HTTP: {response.status}")
                    
                    if response.status == 200:
                        data = await response.json()
                        hours = data.get('hours', [])
                        
                        if hours:
                            sample_hour = hours[0]
                            
                            # Extraire données d'exemple
                            wave_height = sample_hour.get('waveHeight', {})
                            wind_speed = sample_hour.get('windSpeed', {})
                            water_temp = sample_hour.get('waterTemperature', {})
                            
                            print(f"✅ Connexion réussie!")
                            print(f"📈 Points temporels: {len(hours)}")
                            
                            if wave_height:
                                print(f"🌊 Hauteur vague: {list(wave_height.values())[0]} m")
                            if wind_speed:
                                print(f"💨 Vitesse vent: {list(wind_speed.values())[0]} m/s")
                            if water_temp:
                                print(f"🌡️ Temp. eau: {list(water_temp.values())[0]}°C")
                            
                            self.results['stormglass'] = {
                                'status': 'SUCCESS',
                                'data_points': len(hours),
                                'sample_data': {
                                    'wave_height': list(wave_height.values())[0] if wave_height else None,
                                    'wind_speed': list(wind_speed.values())[0] if wind_speed else None,
                                    'water_temp': list(water_temp.values())[0] if water_temp else None
                                }
                            }
                            return True
                        else:
                            print("⚠️ Pas de données hours dans la réponse")
                            self.results['stormglass'] = {'status': 'NO_DATA'}
                            return False
                    
                    elif response.status == 401:
                        print("❌ Authentification échouée - Clé API invalide")
                        self.results['stormglass'] = {'status': 'AUTH_ERROR'}
                        return False
                    
                    elif response.status == 402:
                        print("❌ Quota dépassé - Limite de 50 requêtes/jour atteinte")
                        self.results['stormglass'] = {'status': 'QUOTA_EXCEEDED'}
                        return False
                    
                    else:
                        print(f"❌ Erreur HTTP: {response.status}")
                        self.results['stormglass'] = {'status': 'HTTP_ERROR', 'code': response.status}
                        return False
        
        except Exception as e:
            print(f"❌ Erreur: {e}")
            self.results['stormglass'] = {'status': 'ERROR', 'message': str(e)}
            return False
    
    async def test_jma_api(self):
        """Test Japan Meteorological Agency API"""
        print("\n🇯🇵 Test JMA (Japan Meteorological Agency)...")
        print("-" * 40)
        
        # Tester plusieurs endpoints JMA
        endpoints = [
            {
                'name': 'Wave Data Tokyo Bay',
                'url': 'https://www.jma.go.jp/bosai/wave/data/21004.json'
            },
            {
                'name': 'Wave Forecast',
                'url': 'https://www.jma.go.jp/bosai/forecast/data/forecast/130000.json'
            },
            {
                'name': 'General Info',
                'url': 'https://www.jma.go.jp/bosai/common/const/area.json'
            }
        ]
        
        success_count = 0
        
        for endpoint in endpoints:
            try:
                print(f"📡 Test {endpoint['name']}...")
                
                async with aiohttp.ClientSession() as session:
                    async with session.get(endpoint['url'], timeout=aiohttp.ClientTimeout(total=15)) as response:
                        print(f"   📊 Status: {response.status}")
                        
                        if response.status == 200:
                            data = await response.json()
                            data_size = len(str(data)) if data else 0
                            print(f"   ✅ Succès - Taille données: {data_size} caractères")
                            success_count += 1
                        else:
                            print(f"   ❌ Erreur HTTP: {response.status}")
            
            except Exception as e:
                print(f"   ❌ Erreur: {e}")
        
        if success_count > 0:
            print(f"✅ JMA Connexion réussie! ({success_count}/{len(endpoints)} endpoints)")
            self.results['jma'] = {
                'status': 'SUCCESS',
                'working_endpoints': success_count,
                'total_endpoints': len(endpoints)
            }
            return True
        else:
            print("❌ Aucun endpoint JMA accessible")
            self.results['jma'] = {'status': 'ALL_FAILED'}
            return False
    
    async def test_ais_stream(self):
        """Test AIS Stream API"""
        print("\n🚢 Test AIS Stream...")
        print("-" * 40)
        
        if 'aisstream' not in self.config or not self.config['aisstream'].get('api_key'):
            print("❌ Clé API AIS Stream non configurée")
            self.results['aisstream'] = {'status': 'NO_API_KEY'}
            return False
        
        # Test REST API endpoint pour vérifier l'auth
        info_url = "https://stream.aisstream.io/v0/info"
        headers = {
            'Authorization': f"Bearer {self.config['aisstream']['api_key']}"
        }
        
        try:
            print("📡 Test authentification AIS Stream...")
            print(f"🔑 Clé API: {self.config['aisstream']['api_key'][:20]}...")
            
            async with aiohttp.ClientSession() as session:
                async with session.get(info_url, headers=headers, 
                                     timeout=aiohttp.ClientTimeout(total=15)) as response:
                    print(f"📊 Status HTTP: {response.status}")
                    
                    if response.status == 200:
                        data = await response.json()
                        version = data.get('version', 'Unknown')
                        
                        print(f"✅ Connexion réussie!")
                        print(f"📡 Version API: {version}")
                        
                        # Test rapide WebSocket (connexion seulement)
                        await self._test_ais_websocket()
                        
                        self.results['aisstream'] = {
                            'status': 'SUCCESS',
                            'api_version': version,
                            'websocket_tested': True
                        }
                        return True
                    
                    elif response.status == 401:
                        print("❌ Authentification échouée - Clé API invalide")
                        self.results['aisstream'] = {'status': 'AUTH_ERROR'}
                        return False
                    
                    else:
                        print(f"❌ Erreur HTTP: {response.status}")
                        self.results['aisstream'] = {'status': 'HTTP_ERROR', 'code': response.status}
                        return False
        
        except Exception as e:
            print(f"❌ Erreur: {e}")
            self.results['aisstream'] = {'status': 'ERROR', 'message': str(e)}
            return False
    
    async def _test_ais_websocket(self):
        """Test rapide de la connexion WebSocket AIS"""
        try:
            print("📡 Test WebSocket AIS...")
            
            websocket_url = self.config['aisstream']['websocket_url']
            
            # Message de souscription minimal
            subscribe_message = {
                "APIKey": self.config['aisstream']['api_key'],
                "BoundingBoxes": [{
                    "latMin": 35.0,
                    "latMax": 36.0,
                    "lonMin": 139.0,
                    "lonMax": 140.0
                }],
                "FilterMessageTypes": ["PositionReport"]
            }
            
            # Connexion WebSocket courte
            async with websockets.connect(websocket_url, ping_timeout=10) as websocket:
                await websocket.send(json.dumps(subscribe_message))
                print("   ✅ WebSocket connecté et message envoyé")
                
                # Attendre une réponse rapide (max 5 secondes)
                try:
                    response = await asyncio.wait_for(websocket.recv(), timeout=5.0)
                    print("   📨 Réponse WebSocket reçue")
                except asyncio.TimeoutError:
                    print("   ⏱️ Pas de message reçu (normal pour test rapide)")
        
        except Exception as e:
            print(f"   ⚠️ Test WebSocket échoué: {e}")
    
    async def test_copernicus_marine(self):
        """Test Copernicus Marine Service"""
        print("\n🌊 Test Copernicus Marine Service...")
        print("-" * 40)
        
        if 'copernicus' not in self.config or not self.config['copernicus'].get('username'):
            print("❌ Identifiants Copernicus non configurés")
            self.results['copernicus'] = {'status': 'NO_CREDENTIALS'}
            return False
        
        # Note: Copernicus nécessite généralement leur client Python spécialisé
        # Ici on teste juste la disponibilité du service
        
        try:
            print("📡 Test disponibilité Copernicus...")
            print(f"👤 Utilisateur: {self.config['copernicus']['username']}")
            
            # Test de base sur l'URL principale
            base_url = "https://marine.copernicus.eu"
            
            async with aiohttp.ClientSession() as session:
                async with session.get(base_url, timeout=aiohttp.ClientTimeout(total=15)) as response:
                    print(f"📊 Status HTTP: {response.status}")
                    
                    if response.status == 200:
                        print("✅ Service Copernicus accessible")
                        print("ℹ️  Note: Authentification complète nécessite le client Python Copernicus")
                        
                        self.results['copernicus'] = {
                            'status': 'SERVICE_AVAILABLE',
                            'note': 'Requires copernicus-marine-client for full access'
                        }
                        return True
                    else:
                        print(f"❌ Service inaccessible: {response.status}")
                        self.results['copernicus'] = {'status': 'SERVICE_ERROR', 'code': response.status}
                        return False
        
        except Exception as e:
            print(f"❌ Erreur: {e}")
            self.results['copernicus'] = {'status': 'ERROR', 'message': str(e)}
            return False
    
    def test_integration_imports(self):
        """Test des imports du système d'intégration"""
        print("\n🔧 Test Imports et Intégration...")
        print("-" * 40)
        
        import_tests = [
            ('aiohttp', 'HTTP asynchrone'),
            ('pandas', 'Manipulation données'),
            ('numpy', 'Calculs numériques'),
            ('plotly', 'Visualisations'),
            ('streamlit', 'Interface web'),
            ('yaml', 'Configuration'),
            ('websockets', 'WebSocket AIS')
        ]
        
        success_count = 0
        
        for module_name, description in import_tests:
            try:
                __import__(module_name)
                print(f"✅ {module_name}: {description}")
                success_count += 1
            except ImportError:
                print(f"❌ {module_name}: Non installé")
        
        # Test imports locaux
        sys.path.insert(0, 'src')
        
        local_tests = [
            ('data_collection.weather_api_fixed', 'API météo'),
            ('analysis.weather_window_fixed', 'Analyse fenêtres')
        ]
        
        for module_name, description in local_tests:
            try:
                __import__(module_name)
                print(f"✅ {module_name}: {description}")
                success_count += 1
            except ImportError as e:
                print(f"⚠️ {module_name}: {e}")
        
        total_tests = len(import_tests) + len(local_tests)
        
        self.results['integration'] = {
            'status': 'SUCCESS' if success_count == total_tests else 'PARTIAL',
            'working_imports': success_count,
            'total_imports': total_tests
        }
        
        return success_count > len(import_tests)  # Au moins les dépendances de base
    
    def print_summary(self):
        """Affiche le résumé des tests"""
        print("\n" + "=" * 60)
        print("📊 RÉSUMÉ DES TESTS DE CONNEXION API")
        print("=" * 60)
        
        # Comptage des résultats
        total_apis = len(self.results)
        successful_apis = sum(1 for r in self.results.values() 
                            if r.get('status') in ['SUCCESS', 'SERVICE_AVAILABLE'])
        
        print(f"\n🎯 Résultats Globaux:")
        print(f"   Total APIs testées: {total_apis}")
        print(f"   APIs fonctionnelles: {successful_apis}")
        print(f"   Taux de succès: {successful_apis/total_apis*100:.1f}%")
        
        print(f"\n📋 Détail par API:")
        
        # Résultats détaillés
        status_icons = {
            'SUCCESS': '✅',
            'SERVICE_AVAILABLE': '🟢',
            'PARTIAL': '🟡',
            'NO_API_KEY': '🔑',
            'NO_CREDENTIALS': '🔑',
            'AUTH_ERROR': '🚫',
            'QUOTA_EXCEEDED': '📊',
            'TIMEOUT': '⏱️',
            'ERROR': '❌',
            'HTTP_ERROR': '🌐',
            'NO_DATA': '📭'
        }
        
        for api_name, result in self.results.items():
            status = result.get('status', 'UNKNOWN')
            icon = status_icons.get(status, '❓')
            
            print(f"   {icon} {api_name.upper()}: {status}")
            
            # Informations supplémentaires
            if status == 'SUCCESS':
                if 'data_points' in result:
                    print(f"      📈 Points de données: {result['data_points']}")
                if 'sample_data' in result:
                    sample = result['sample_data']
                    for key, value in sample.items():
                        if value is not None:
                            print(f"      📊 {key}: {value}")
            
            elif status in ['AUTH_ERROR', 'NO_API_KEY']:
                print(f"      🔧 Action: Vérifier clés API dans config/api_keys.yml")
            
            elif status == 'QUOTA_EXCEEDED':
                print(f"      ⏰ Action: Attendre renouvellement quota (24h)")
            
            elif 'message' in result:
                print(f"      📝 Détail: {result['message']}")
        
        print(f"\n🚀 Recommandations:")
        
        if successful_apis == total_apis:
            print("   🎉 Parfait! Toutes les APIs fonctionnent")
            print("   ✅ Prêt pour le déploiement complet")
        
        elif successful_apis >= total_apis * 0.7:
            print("   👍 Bon! La plupart des APIs fonctionnent")
            print("   🔧 Corriger les APIs manquantes si besoin")
        
        elif successful_apis > 0:
            print("   ⚠️ Partiel - Certaines APIs fonctionnent")
            print("   🛠️ Vérifier configuration et clés API")
            print("   📊 Application utilisera les données disponibles")
        
        else:
            print("   🚨 Problème - Aucune API ne fonctionne")
            print("   🔧 Vérifier connexion internet et configuration")
            print("   💡 Utiliser mode 'sample data' en attendant")
        
        print(f"\n💡 Pour lancer l'application:")
        print("   python launch_flng_app.py")
        print("   OU")
        print("   streamlit run src/main.py")
        
        print(f"\n📁 Fichiers importants:")
        print("   🔑 config/api_keys.yml - Configuration APIs")
        print("   💾 data/cache/ - Cache des données")
        print("   📋 Ce test - test_api_connections.py")

async def main():
    """Fonction principale du test"""
    tester = APIConnectionTester()
    
    # En-tête
    tester.print_header()
    
    # Tests des imports
    tester.test_integration_imports()
    
    # Tests des APIs
    await tester.test_open_meteo_marine()
    await tester.test_stormglass_api()
    await tester.test_jma_api()
    await tester.test_ais_stream()
    await tester.test_copernicus_marine()
    
    # Résumé
    tester.print_summary()

if __name__ == "__main__":
    print("🚀 Démarrage du test de connexions API...")
    asyncio.run(main())