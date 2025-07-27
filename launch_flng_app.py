#!/usr/bin/env python3
"""
FLNG Operations Analytics Platform - Launcher Script
Ensures all dependencies are installed and launches the application
"""

import subprocess
import sys
import os
import importlib
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def check_and_install_dependencies():
    """Check and install required dependencies"""
    required_packages = {
        'streamlit': 'streamlit>=1.28.0',
        'pandas': 'pandas>=1.5.0',
        'numpy': 'numpy>=1.21.0',
        'plotly': 'plotly>=5.15.0',
        'aiohttp': 'aiohttp>=3.8.0',
        'requests': 'requests>=2.28.0',
        'PyYAML': 'PyYAML>=6.0',
        'python-dateutil': 'python-dateutil>=2.8.0',
        'pyarrow': 'pyarrow>=10.0.0',
        'scipy': 'scipy>=1.9.0',
        'scikit-learn': 'scikit-learn>=1.1.0'
    }
    
    missing_packages = []
    
    for package_name, pip_name in required_packages.items():
        try:
            importlib.import_module(package_name.replace('-', '_'))
            print(f"✅ {package_name} is installed")
        except ImportError:
            print(f"❌ {package_name} is missing")
            missing_packages.append(pip_name)
    
    if missing_packages:
        print(f"\n📦 Installing {len(missing_packages)} missing packages...")
        for package in missing_packages:
            print(f"Installing {package}...")
            if install_package(package):
                print(f"✅ {package} installed successfully")
            else:
                print(f"❌ Failed to install {package}")
                return False
    
    return True

def setup_directories():
    """Create necessary directories"""
    directories = [
        'data/cache',
        'data/exports', 
        'logs',
        'config'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Directory created/verified: {directory}")

def setup_config_files():
    """Setup configuration files"""
    config_dir = Path("config")
    
    # Create api_keys.yml if it doesn't exist
    api_keys_file = config_dir / "api_keys.yml"
    if not api_keys_file.exists():
        api_keys_content = """# API Keys Configuration
# Real API keys for FLNG Operations Analytics Platform

# Copernicus Marine Service
copernicus:
  username: "leodansand@gmail.com"
  password: "VOTRE_MOT_DE_PASSE"
  base_url: "https://marine.copernicus.eu"

# StormGlass.io API  
stormglass:
  api_key: "VOTRE_API_KEY_1"
  base_url: "https://api.stormglass.io/v2"
  daily_limit: 50
  rate_limit_per_hour: 10

# Open-Meteo (no API key required)
open_meteo:
  base_url: "https://marine-api.open-meteo.com/v1/marine"
  rate_limit_per_hour: 10000

# AIS Stream
aisstream:
  api_key: "VOTRE_API_KEY_2"
  websocket_url: "wss://stream.aisstream.io/v0/stream"
  rate_limit_per_hour: 1000

# Japan Meteorological Agency
jma:
  base_url: "https://www.jma.go.jp/bosai/wave/"
  rate_limit_per_hour: 60
"""
        with open(api_keys_file, 'w') as f:
            f.write(api_keys_content)
        print(f"✅ Created {api_keys_file}")
    
    # Create safety_thresholds.yml if it doesn't exist
    safety_file = config_dir / "safety_thresholds.yml"
    if not safety_file.exists():
        safety_content = """# FLNG Operations Safety Thresholds Configuration
# Based on OCIMF MEG4 and industry best practices

wind_speed:
  normal: 15.0
  caution: 20.0
  critical: 25.0

wave_height:
  normal: 2.0
  caution: 3.0
  critical: 4.0

wave_period:
  min: 6.0
  max: 15.0

visibility:
  min: 1000.0

current_speed:
  max: 2.0

combined_sea_state:
  max_wind_wave_ratio: 0.7
"""
        with open(safety_file, 'w') as f:
            f.write(safety_content)
        print(f"✅ Created {safety_file}")
    
    # Create regions.yml if it doesn't exist
    regions_file = config_dir / "regions.yml"
    if not regions_file.exists():
        regions_content = """# Geographic Regions Configuration
regions:
  tokyo_bay:
    name: "Tokyo Bay"
    coordinates:
      center: [35.5, 139.8]
      boundary_box:
        north: 35.7
        south: 35.3
        east: 140.0
        west: 139.6
    protection_level: "protected"
    
  osaka_bay:
    name: "Osaka Bay"
    coordinates:
      center: [34.5, 135.3]
      boundary_box:
        north: 34.7
        south: 34.3
        east: 135.5
        west: 135.0
    protection_level: "protected"
    
  nagoya:
    name: "Nagoya"
    coordinates:
      center: [35.0, 136.9]
      boundary_box:
        north: 35.2
        south: 34.8
        east: 137.1
        west: 136.7
    protection_level: "protected"
"""
        with open(regions_file, 'w') as f:
            f.write(regions_content)
        print(f"✅ Created {regions_file}")

def test_api_connection():
    """Test if APIs are accessible"""
    import asyncio
    import sys
    import os
    
    # Add src to Python path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(current_dir, 'src')
    sys.path.insert(0, src_dir)
    
    try:
        from data_collection.weather_api_fixed import MarineWeatherCollector
        
        async def test():
            collector = MarineWeatherCollector()
            # Quick test with small time range
            from datetime import datetime, timedelta
            end_time = datetime.now()
            start_time = end_time - timedelta(hours=3)
            
            try:
                data = await collector.collect_region_data('Tokyo Bay', start_time, end_time)
                if not data.empty:
                    print(f"✅ API test successful - got {len(data)} data points")
                    return True
                else:
                    print("⚠️ API test returned no data (but connection works)")
                    return True
            except Exception as e:
                print(f"⚠️ API test failed: {e}")
                print("   (Will use sample data in application)")
                return True  # Don't fail the launch
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(test())
        loop.close()
        return result
        
    except Exception as e:
        print(f"⚠️ Could not test APIs: {e}")
        return True  # Don't fail the launch

def launch_streamlit():
    """Launch the Streamlit application"""
    print("\n🚀 Launching FLNG Operations Analytics Platform...")
    print("🌐 The application will open in your web browser")
    print("📊 Access URL: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the application\n")
    
    # Launch Streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "src/main.py",
            "--server.port=8501",
            "--server.address=0.0.0.0",
            "--theme.base=dark",
            "--browser.gatherUsageStats=false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error launching application: {e}")

def main():
    """Main launcher function"""
    print("🚢 FLNG Operations Analytics Platform Launcher")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Setup directories
    print("\n📁 Setting up directories...")
    setup_directories()
    
    # Setup config files
    print("\n⚙️ Setting up configuration...")
    setup_config_files()
    
    # Check and install dependencies
    print("\n📦 Checking dependencies...")
    if not check_and_install_dependencies():
        print("❌ Failed to install required dependencies")
        return
    
    # Test API connections
    print("\n🌐 Testing API connections...")
    test_api_connection()
    
    # Launch application
    print("\n✅ Setup complete!")
    launch_streamlit()

if __name__ == "__main__":
    main()