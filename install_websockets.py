#!/usr/bin/env python3
"""
Installation Automatique WebSockets
Solution express pour corriger le problème
"""

import subprocess
import sys

def install_websockets_auto():
    """Installe websockets automatiquement"""
    
    print("📦 Installation automatique websockets...")
    
    try:
        # Essayer d'importer d'abord
        import websockets
        print("✅ websockets déjà installé!")
        return True
    except ImportError:
        pass
    
    print("🔄 Installation en cours...")
    
    try:
        # Installation
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "websockets>=12.0", "--quiet"
        ])
        
        # Vérifier installation
        import websockets
        print("✅ websockets installé avec succès!")
        print(f"📦 Version: {websockets.__version__}")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Erreur installation: {e}")
        return False
    except ImportError:
        print("❌ Installation échouée - module non importable")
        return False
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def main():
    """Installation express"""
    
    print("🚀 Installation Express WebSockets")
    print("=" * 35)
    
    if install_websockets_auto():
        print("\n🎉 SUCCÈS!")
        print("✅ WebSockets prêt pour AIS Stream")
        print("\n🧪 Vous pouvez maintenant utiliser:")
        print("   python test_ais_simple.py")
        print("   python check_apis.py")
        print("   python launch_flng_app.py")
        
    else:
        print("\n⚠️ Installation échouée")
        print("💡 Solutions alternatives:")
        print("   python instant_ais_test.py    # Test sans websockets")
        print("   python check_apis.py         # Test autres APIs")
        print("\n🔧 Installation manuelle:")
        print("   pip install websockets")

if __name__ == "__main__":
    main()