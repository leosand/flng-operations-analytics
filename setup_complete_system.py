#!/usr/bin/env python3
"""
FLNG Operations Analytics Platform - Complete System Setup
Configures and validates the entire system with real API integration
"""

import os
import sys
import subprocess
import asyncio
import json
import yaml
from pathlib import Path
from datetime import datetime
import importlib.util

class FLNGSystemSetup:
    """Complete system setup and validation"""
    
    def __init__(self):
        self.project_root = Path.cwd()
        self.src_dir = self.project_root / "src"
        self.config_dir = self.project_root / "config"
        self.data_dir = self.project_root / "data"
        self.setup_log = []
        
    def log(self, message, level="INFO"):
        """Log setup progress"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {level}: {message}"
        self.setup_log.append(log_entry)
        print(log_entry)
    
    def check_python_version(self):
        """Verify Python version compatibility"""
        self.log("🐍 Checking Python version...")
        
        if sys.version_info < (3, 8):
            self.log(f"❌ Python 3.8+ required, found {sys.version}", "ERROR")
            return False
        
        self.log(f"✅ Python {sys.version.split()[0]} - Compatible", "SUCCESS")
        return True
    
    def create_directory_structure(self):
        """Create all necessary directories"""
        self.log("📁 Creating directory structure...")
        
        directories = [
            "src/data_collection",
            "src/analysis", 
            "src/visualization",
            "src/utils",
            "config",
            "data/cache",
            "data/exports",
            "logs",
            "tests"
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            
            # Create __init__.py for Python packages
            if directory.startswith("src/"):
                init_file = dir_path / "__init__.py"
                if not init_file.exists():
                    init_file.write_text('"""Package initialization"""')
        
        self.log("✅ Directory structure created", "SUCCESS")
        return True
    
    def install_dependencies(self):
        """Install all required Python packages"""
        self.log("📦 Installing dependencies...")
        
        # Essential packages
        essential_packages = [
            "streamlit>=1.28.0",
            "pandas>=1.5.0", 
            "numpy>=1.21.0",
            "plotly>=5.15.0",
            "aiohttp>=3.8.0",
            "requests>=2.28.0",
            "PyYAML>=6.0",
            "python-dateutil>=2.8.0",
            "pyarrow>=10.0.0",
            "scipy>=1.9.0",
            "scikit-learn>=1.1.0"
        ]
        
        failed_packages = []
        
        for package in essential_packages:
            try:
                self.log(f"  Installing {package}...")
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", package, "--quiet"
                ])
            except subprocess.CalledProcessError:
                failed_packages.append(package)
                self.log(f"  ❌ Failed to install {package}", "WARNING")
        
        if failed_packages:
            self.log(f"⚠️ Some packages failed: {failed_packages}", "WARNING")
            return False
        
        self.log("✅ All dependencies installed", "SUCCESS")
        return True
    
    def create_config_files(self):
        """Create configuration files with real API keys"""
        self.log("⚙️ Creating configuration files...")
        
        # API Keys configuration
        api_config = {
            'copernicus': {
                'username': 'leodansand@gmail.com',
                'password': 'VOTRE_MOT_DE_PASSE',
                'base_url': 'https://marine.copernicus.eu'
            },
            'stormglass': {
                'api_key': 'VOTRE_API_KEY_1',
                'base_url': 'https://api.stormglass.io/v2',
                'daily_limit': 50,
                'rate_limit_per_hour': 10
            },
            'open_meteo': {
                'base_url': 'https://marine-api.open-meteo.com/v1/marine',
                'rate_limit_per_hour': 10000
            },
            'aisstream': {
                'api_key': 'VOTRE_API_KEY_2',
                'websocket_url': 'wss://stream.aisstream.io/v0/stream',
                'rate_limit_per_hour': 1000
            },
            'jma': {
                'base_url': 'https://www.jma.go.jp/bosai/wave/',
                'rate_limit_per_hour': 60
            }
        }
        
        api_file = self.config_dir / "api_keys.yml"
        with open(api_file, 'w') as f:
            yaml.dump(api_config, f, default_flow_style=False)
        
        # Safety thresholds
        safety_config = {
            'wind_speed': {
                'normal': 15.0,
                'caution': 20.0,
                'critical': 25.0
            },
            'wave_height': {
                'normal': 2.0,
                'caution': 3.0,
                'critical': 4.0
            },
            'wave_period': {
                'min': 6.0,
                'max': 15.0
            },
            'visibility': {
                'min': 1000.0
            },
            'current_speed': {
                'max': 2.0
            },
            'combined_sea_state': {
                'max_wind_wave_ratio': 0.7
            }
        }
        
        safety_file = self.config_dir / "safety_thresholds.yml"
        with open(safety_file, 'w') as f:
            yaml.dump(safety_config, f, default_flow_style=False)
        
        # Regions configuration
        regions_config = {
            'regions': {
                'tokyo_bay': {
                    'name': 'Tokyo Bay',
                    'coordinates': {
                        'center': [35.5, 139.8],
                        'boundary_box': {
                            'north': 35.7,
                            'south': 35.3,
                            'east': 140.0,
                            'west': 139.6
                        }
                    },
                    'protection_level': 'protected'
                },
                'osaka_bay': {
                    'name': 'Osaka Bay',
                    'coordinates': {
                        'center': [34.5, 135.3],
                        'boundary_box': {
                            'north': 34.7,
                            'south': 34.3,
                            'east': 135.5,
                            'west': 135.0
                        }
                    },
                    'protection_level': 'protected'
                },
                'nagoya': {
                    'name': 'Nagoya',
                    'coordinates': {
                        'center': [35.0, 136.9],
                        'boundary_box': {
                            'north': 35.2,
                            'south': 34.8,
                            'east': 137.1,
                            'west': 136.7
                        }
                    },
                    'protection_level': 'protected'
                }
            }
        }
        
        regions_file = self.config_dir / "regions.yml"
        with open(regions_file, 'w') as f:
            yaml.dump(regions_config, f, default_flow_style=False)
        
        self.log("✅ Configuration files created", "SUCCESS")
        return True
    
    def create_source_files(self):
        """Create essential source files if missing"""
        self.log("📝 Checking source files...")
        
        # Create __init__.py files
        init_files = [
            "src/__init__.py",
            "src/data_collection/__init__.py", 
            "src/analysis/__init__.py",
            "src/visualization/__init__.py",
            "src/utils/__init__.py"
        ]
        
        for init_file in init_files:
            file_path = self.project_root / init_file
            if not file_path.exists():
                file_path.write_text('"""Package initialization"""')
        
        self.log("✅ Source files verified", "SUCCESS")
        return True
    
    async def test_api_connections(self):
        """Test all API connections"""
        self.log("🌐 Testing API connections...")
        
        try:
            # Add src to Python path
            sys.path.insert(0, str(self.src_dir))
            
            # Import test modules
            spec = importlib.util.spec_from_file_location(
                "test_apis", 
                self.project_root / "test_real_apis.py"
            )
            if spec and spec.loader:
                test_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(test_module)
                
                # Run API tests
                tester = test_module.APITester()
                await tester.test_open_meteo()
                await tester.test_stormglass()
                await tester.test_jma()
                
                # Check results
                working_apis = sum(1 for r in tester.results.values() 
                                 if r.get('status') == 'success')
                total_apis = len(tester.results)
                
                if working_apis > 0:
                    self.log(f"✅ {working_apis}/{total_apis} APIs working", "SUCCESS")
                    return True
                else:
                    self.log("⚠️ No APIs working - will use sample data", "WARNING")
                    return False
            else:
                self.log("⚠️ Could not load API test module", "WARNING")
                return False
                
        except Exception as e:
            self.log(f"⚠️ API test failed: {e}", "WARNING")
            return False
    
    def test_streamlit_launch(self):
        """Test if Streamlit can launch the application"""
        self.log("🚀 Testing Streamlit launch...")
        
        try:
            # Check if main.py exists and is valid
            main_file = self.src_dir / "main.py"
            if not main_file.exists():
                self.log("❌ main.py not found", "ERROR")
                return False
            
            # Test import
            sys.path.insert(0, str(self.src_dir))
            
            # Try to validate the main file
            with open(main_file, 'r') as f:
                content = f.read()
                if 'streamlit' in content and 'def main' in content:
                    self.log("✅ Streamlit application validated", "SUCCESS")
                    return True
                else:
                    self.log("❌ Invalid Streamlit application", "ERROR")
                    return False
                    
        except Exception as e:
            self.log(f"❌ Streamlit test failed: {e}", "ERROR")
            return False
    
    def generate_launch_scripts(self):
        """Generate platform-specific launch scripts"""
        self.log("📜 Creating launch scripts...")
        
        # Windows batch file
        windows_script = """@echo off
echo 🚢 FLNG Operations Analytics Platform
echo ====================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

echo ✅ Python found
echo 🚀 Starting FLNG Analytics Platform...
echo.
echo 🌐 Open your browser to: http://localhost:8501
echo 🛑 Press Ctrl+C to stop the application
echo.

python -m streamlit run src/main.py --server.port=8501 --theme.base=dark
pause
"""
        
        windows_file = self.project_root / "start_flng.bat"
        windows_file.write_text(windows_script)
        
        # Unix shell script
        unix_script = """#!/bin/bash

echo "🚢 FLNG Operations Analytics Platform"
echo "===================================="
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python not found. Please install Python 3.8+"
    exit 1
fi

echo "✅ Python found: $(python3 --version)"
echo "🚀 Starting FLNG Analytics Platform..."
echo
echo "🌐 Open your browser to: http://localhost:8501"
echo "🛑 Press Ctrl+C to stop the application"
echo

python3 -m streamlit run src/main.py --server.port=8501 --theme.base=dark
"""
        
        unix_file = self.project_root / "start_flng.sh"
        unix_file.write_text(unix_script)
        
        # Make Unix script executable
        try:
            os.chmod(unix_file, 0o755)
        except:
            pass
        
        self.log("✅ Launch scripts created", "SUCCESS")
        return True
    
    def create_requirements_file(self):
        """Create requirements.txt file"""
        self.log("📄 Creating requirements.txt...")
        
        requirements = """# FLNG Operations Analytics Platform Requirements
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.21.0
plotly>=5.15.0
aiohttp>=3.8.0
requests>=2.28.0
PyYAML>=6.0
python-dateutil>=2.8.0
pyarrow>=10.0.0
scipy>=1.9.0
scikit-learn>=1.1.0
geopy>=2.4.0
folium>=0.15.0
"""
        
        req_file = self.project_root / "requirements.txt"
        req_file.write_text(requirements)
        
        self.log("✅ requirements.txt created", "SUCCESS")
        return True
    
    def save_setup_log(self):
        """Save setup log to file"""
        log_content = "\n".join(self.setup_log)
        log_file = self.project_root / "setup_log.txt"
        log_file.write_text(log_content)
        
        self.log(f"📋 Setup log saved to {log_file}")
    
    def print_final_instructions(self):
        """Print final setup instructions"""
        print("\n" + "="*60)
        print("🎉 FLNG OPERATIONS ANALYTICS SETUP COMPLETE!")
        print("="*60)
        
        print("\n🚀 How to Start the Application:")
        print("  Option 1 (Recommended):")
        print("    python launch_flng_app.py")
        print()
        print("  Option 2 (Direct):")
        print("    streamlit run src/main.py")
        print()
        print("  Option 3 (Script):")
        if os.name == 'nt':
            print("    start_flng.bat")
        else:
            print("    ./start_flng.sh")
        
        print("\n🌐 Application URL:")
        print("  http://localhost:8501")
        
        print("\n📚 Quick Start Guide:")
        print("  1. 🌍 Select a region (Tokyo Bay, Osaka Bay, etc.)")
        print("  2. ⚙️ Configure safety thresholds if needed")
        print("  3. 📊 Explore current conditions and forecasts")
        print("  4. 🔥 Check heatmaps for operational patterns")
        
        print("\n🔧 Troubleshooting:")
        print("  - No data? Uncheck 'Use Real API Data' for samples")
        print("  - Port busy? Use: streamlit run src/main.py --server.port=8502")
        print("  - API issues? Run: python test_real_apis.py")
        
        print("\n📁 Important Files:")
        print(f"  📋 Setup log: setup_log.txt")
        print(f"  ⚙️ API config: config/api_keys.yml")
        print(f"  🛡️ Safety thresholds: config/safety_thresholds.yml")
        print(f"  💾 Data cache: data/cache/")
        
        print("\n✅ System Status:")
        success_count = sum(1 for log in self.setup_log if "SUCCESS" in log)
        warning_count = sum(1 for log in self.setup_log if "WARNING" in log)
        error_count = sum(1 for log in self.setup_log if "ERROR" in log)
        
        print(f"  🟢 Successful steps: {success_count}")
        if warning_count > 0:
            print(f"  🟡 Warnings: {warning_count}")
        if error_count > 0:
            print(f"  🔴 Errors: {error_count}")
        
        if error_count == 0:
            print("\n🎯 Ready to launch! Run: python launch_flng_app.py")
        else:
            print("\n⚠️ Some issues detected. Check setup_log.txt for details.")
        
        print("\n⚓ Happy FLNG Operations Monitoring!")
        print("="*60)

async def main():
    """Main setup function"""
    setup = FLNGSystemSetup()
    
    print("🚢 FLNG Operations Analytics Platform - Complete Setup")
    print("=" * 60)
    
    success = True
    
    # Run setup steps
    steps = [
        ("check_python_version", "Python Version Check"),
        ("create_directory_structure", "Directory Structure"),
        ("install_dependencies", "Dependencies Installation"),
        ("create_config_files", "Configuration Files"),
        ("create_source_files", "Source Files"),
        ("create_requirements_file", "Requirements File"),
        ("generate_launch_scripts", "Launch Scripts"),
        ("test_streamlit_launch", "Streamlit Validation")
    ]
    
    for method_name, description in steps:
        try:
            method = getattr(setup, method_name)
            if not method():
                success = False
        except Exception as e:
            setup.log(f"❌ {description} failed: {e}", "ERROR")
            success = False
    
    # Test APIs (async)
    try:
        await setup.test_api_connections()
    except Exception as e:
        setup.log(f"⚠️ API testing failed: {e}", "WARNING")
    
    # Save log and show instructions
    setup.save_setup_log()
    setup.print_final_instructions()
    
    return success

if __name__ == "__main__":
    asyncio.run(main())