#!/usr/bin/env python3
"""
Test AIS Stream Simple - WebSocket Seulement
"""

import asyncio
import websockets
import json
import yaml
import requests

def test_ais_simple():
    """Test simple d'AIS Stream"""
    
    print("🚢 Test AIS Stream Simple")
    print("=" * 25)
    
    # 1. Vérifier config
    try:
        with open("config/api_keys.yml", 'r') as f:
            config = yaml.safe_load(f)
        api_key = config['aisstream']['api_key']
        print(f"🔑 Clé API: {api_key[:15]}...")
    except Exception as e:
        print(f"❌ Erreur config: {e}")
        return False
    
    # 2. Test site web principal
    print("\n📡 Test site web...", end=" ")
    try:
        response = requests.get("https://aisstream.io", timeout=10)
        if response.status_code in [200, 301, 302]:
            print("✅ Site accessible")
            site_ok = True
        else:
            print(f"⚠️ HTTP {response.status_code}")
            site_ok = False
    except:
        print("❌ Site inaccessible")
        site_ok = False
    
    # 3. Test WebSocket rapide
    print("🔗 Test WebSocket...", end=" ")
    websocket_ok = asyncio.run(test_websocket(api_key))
    
    # 4. Résumé
    print(f"\n📊 Résultats:")
    print(f"   Site web: {'✅' if site_ok else '❌'}")
    print(f"   WebSocket: {'✅' if websocket_ok else '❌'}")
    
    if websocket_ok:
        print("\n🎉 AIS Stream fonctionne!")
        print("💡 WebSocket est opérationnel (principal)")
        print("⚠️ Erreur HTTP 404 sur REST peut être ignorée")
        return True
    elif site_ok:
        print("\n⚠️ Site accessible mais WebSocket échoue")
        print("🔧 Vérifier clé API ou réessayer plus tard")
        return False
    else:
        print("\n❌ AIS Stream complètement inaccessible")
        print("🌐 Vérifier connexion internet")
        return False

async def test_websocket(api_key):
    """Test WebSocket rapide"""
    try:
        websocket_url = "wss://stream.aisstream.io/v0/stream"
        
        # Message minimal
        message = {
            "APIKey": api_key,
            "BoundingBoxes": [{
                "latMin": 35.0, "latMax": 36.0,
                "lonMin": 139.0, "lonMax": 140.0
            }],
            "FilterMessageTypes": ["PositionReport"]
        }
        
        # Test connexion courte
        async with websockets.connect(websocket_url, ping_timeout=5) as websocket:
            await websocket.send(json.dumps(message))
            print("✅ WebSocket connecté")
            return True
            
    except websockets.exceptions.InvalidStatusCode as e:
        if e.status_code == 401:
            print("❌ Auth WebSocket")
        else:
            print(f"❌ WebSocket {e.status_code}")
        return False
    except Exception as e:
        print(f"❌ WebSocket: {str(e)[:30]}...")
        return False

if __name__ == "__main__":
    success = test_ais_simple()
    
    print(f"\n🎯 Conclusion:")
    if success:
        print("   ✅ AIS Stream utilisable dans l'application")
        print("   📡 WebSocket fonctionnel pour données temps réel")
    else:
        print("   ❌ AIS Stream indisponible")
        print("   💡 Application fonctionnera sans données AIS")
    
    print(f"\n🧪 Autres tests: python check_apis.py")
