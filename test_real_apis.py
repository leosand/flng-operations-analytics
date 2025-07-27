#!/usr/bin/env python3
"""
Script de Test des APIs Réelles - FLNG Operations Analytics
Teste toutes les intégrations API avec vos clés réelles
"""

import asyncio
import sys
import os
import pandas as pd
from datetime import datetime, timedelta
import yaml
import aiohttp
import json

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
sys.path.insert(0, src_dir)

class APITester:
    """Test all API integrations"""
    
    def __init__(self):
        self.config = self._load_config()
        self.results = {}
    
    def _load_config(self):
        """Load API configuration"""
        config_file = "config/api_keys.yml"
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        else:
            print("❌ Config file not found: config/api_keys.yml")
            return {}
    
    async def test_open_meteo(self):
        """Test Open-Meteo Marine API (Free)"""
        print("\n🌊 Testing Open-Meteo Marine API...")
        
        url = "https://marine-api.open-meteo.com/v1/marine"
        params = {
            'latitude': 35.5,
            'longitude': 139.8,
            'hourly': 'wave_height,wave_direction,wave_period',
            'timezone': 'auto',
            'forecast_days': 1
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        if 'hourly' in data and data['hourly']:
                            hourly = data['hourly']
                            points = len(hourly.get('time', []))
                            print(f"✅ Open-Meteo: Got {points} data points")
                            print(f"   Sample wave height: {hourly.get('wave_height', [0])[0] if hourly.get('wave_height') else 'N/A'} m")
                            self.results['open_meteo'] = {'status': 'success', 'points': points}
                            return True
                        else:
                            print("⚠️ Open-Meteo: No hourly data in response")
                            self.results['open_meteo'] = {'status': 'no_data', 'points': 0}
                            return False
                    else:
                        print(f"❌ Open-Meteo: HTTP {response.status}")
                        self.results['open_meteo'] = {'status': 'http_error', 'code': response.status}
                        return False
        except Exception as e:
            print(f"❌ Open-Meteo: {e}")
            self.results['open_meteo'] = {'status': 'error', 'message': str(e)}
            return False
    
    async def test_stormglass(self):
        """Test StormGlass API (Premium)"""
        print("\n⛈️ Testing StormGlass API...")
        
        if 'stormglass' not in self.config or not self.config['stormglass'].get('api_key'):
            print("⚠️ StormGlass: No API key configured")
            self.results['stormglass'] = {'status': 'no_key'}
            return False
        
        url = "https://api.stormglass.io/v2/weather/point"
        headers = {
            'Authorization': self.config['stormglass']['api_key']
        }
        params = {
            'lat': 35.5,
            'lng': 139.8,
            'params': 'waveHeight,windSpeed,waterTemperature',
            'source': 'noaa',
            'start': int((datetime.now() - timedelta(hours=1)).timestamp()),
            'end': int(datetime.now().timestamp())
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        hours = data.get('hours', [])
                        if hours:
                            print(f"✅ StormGlass: Got {len(hours)} data points")
                            sample = hours[0]
                            wave_height = sample.get('waveHeight', {})
                            if wave_height:
                                print(f"   Sample wave height: {list(wave_height.values())[0]} m")
                            self.results['stormglass'] = {'status': 'success', 'points': len(hours)}
                            return True
                        else:
                            print("⚠️ StormGlass: No hours data in response")
                            self.results['stormglass'] = {'status': 'no_data', 'points': 0}
                            return False
                    elif response.status == 401:
                        print("❌ StormGlass: Authentication failed (check API key)")
                        self.results['stormglass'] = {'status': 'auth_error'}
                        return False
                    elif response.status == 402:
                        print("❌ StormGlass: Quota exceeded")
                        self.results['stormglass'] = {'status': 'quota_exceeded'}
                        return False
                    else:
                        print(f"❌ StormGlass: HTTP {response.status}")
                        self.results['stormglass'] = {'status': 'http_error', 'code': response.status}
                        return False
        except Exception as e:
            print(f"❌ StormGlass: {e}")
            self.results['stormglass'] = {'status': 'error', 'message': str(e)}
            return False
    
    async def test_jma(self):
        """Test Japan Meteorological Agency API"""
        print("\n🇯🇵 Testing JMA API...")
        
        # Test wave data endpoint
        url = "https://www.jma.go.jp/bosai/wave/data/21004.json"  # Tokyo Bay buoy
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status == 200:
                        data = await response.json()
                        if data:
                            print(f"✅ JMA: Connection successful")
                            print(f"   Data type: {type(data)}")
                            self.results['jma'] = {'status': 'success', 'data_type': str(type(data))}
                            return True
                        else:
                            print("⚠️ JMA: Empty response")
                            self.results['jma'] = {'status': 'empty_response'}
                            return False
                    else:
                        print(f"❌ JMA: HTTP {response.status}")
                        self.results['jma'] = {'status': 'http_error', 'code': response.status}
                        return False
        except Exception as e:
            print(f"❌ JMA: {e}")
            self.results['jma'] = {'status': 'error', 'message': str(e)}
            return False
    
    async def test_ais_stream(self):
        """Test AIS Stream WebSocket"""
        print("\n🚢 Testing AIS Stream...")
        
        if 'aisstream' not in self.config or not self.config['aisstream'].get('api_key'):
            print("⚠️ AIS Stream: No API key configured")
            self.results['aisstream'] = {'status': 'no_key'}
            return False
        
        # Test REST API endpoint first
        url = "https://stream.aisstream.io/v0/info"
        headers = {
            'Authorization': f"Bearer {self.config['aisstream']['api_key']}"
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        print(f"✅ AIS Stream: Authentication successful")
                        print(f"   API Info: {data.get('version', 'Unknown version')}")
                        self.results['aisstream'] = {'status': 'success', 'version': data.get('version')}
                        return True
                    elif response.status == 401:
                        print("❌ AIS Stream: Authentication failed (check API key)")
                        self.results['aisstream'] = {'status': 'auth_error'}
                        return False
                    else:
                        print(f"❌ AIS Stream: HTTP {response.status}")
                        self.results['aisstream'] = {'status': 'http_error', 'code': response.status}
                        return False
        except Exception as e:
            print(f"❌ AIS Stream: {e}")
            self.results['aisstream'] = {'status': 'error', 'message': str(e)}
            return False
    
    async def test_integration(self):
        """Test integration with our weather collector"""
        print("\n🔧 Testing Integration...")
        
        try:
            from data_collection.weather_api_fixed import MarineWeatherCollector
            
            collector = MarineWeatherCollector()
            end_time = datetime.now()
            start_time = end_time - timedelta(hours=3)
            
            data = await collector.collect_region_data('Tokyo Bay', start_time, end_time)
            
            if not data.empty:
                print(f"✅ Integration: Got {len(data)} data points")
                print(f"   Columns: {list(data.columns)[:5]}...")  # Show first 5 columns
                print(f"   Data sources: {data['data_source'].unique()}")
                
                # Show sample data
                sample = data.iloc[0]
                print(f"   Sample wave height: {sample.get('wave_height_significant', 'N/A')} m")
                print(f"   Sample wind speed: {sample.get('wind_speed_10m', 'N/A')} m/s")
                
                self.results['integration'] = {
                    'status': 'success', 
                    'points': len(data),
                    'sources': list(data['data_source'].unique())
                }
                return True
            else:
                print("⚠️ Integration: No data returned")
                self.results['integration'] = {'status': 'no_data'}
                return False
                
        except Exception as e:
            print(f"❌ Integration: {e}")
            self.results['integration'] = {'status': 'error', 'message': str(e)}
            return False
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*60)
        print("📊 API TEST SUMMARY")
        print("="*60)
        
        total_tests = len(self.results)
        successful_tests = sum(1 for r in self.results.values() if r.get('status') == 'success')
        
        print(f"Total APIs tested: {total_tests}")
        print(f"Successful: {successful_tests}")
        print(f"Failed: {total_tests - successful_tests}")
        print(f"Success rate: {successful_tests/total_tests*100:.1f}%")
        
        print("\nDetailed Results:")
        for api, result in self.results.items():
            status = result.get('status', 'unknown')
            emoji = "✅" if status == 'success' else "❌" if 'error' in status else "⚠️"
            print(f"  {emoji} {api}: {status}")
            
            if status == 'success' and 'points' in result:
                print(f"     Data points: {result['points']}")
            elif 'message' in result:
                print(f"     Error: {result['message']}")
        
        print("\n🎯 Recommendations:")
        if successful_tests == 0:
            print("❌ No APIs working - check internet connection and API keys")
        elif successful_tests < total_tests:
            print("⚠️ Some APIs failed - application will use available sources")
            print("   Enable 'Use Sample Data' if real data is insufficient")
        else:
            print("✅ All APIs working - ready for full operation!")
        
        print("\n🚀 Next Steps:")
        print("1. Run: python launch_flng_app.py")
        print("2. Open: http://localhost:8501")
        print("3. Select region and start monitoring!")

async def main():
    """Main test function"""
    print("🚢 FLNG Operations Analytics - API Testing")
    print("="*50)
    
    tester = APITester()
    
    # Run all tests
    await tester.test_open_meteo()
    await tester.test_stormglass()
    await tester.test_jma()
    await tester.test_ais_stream()
    await tester.test_integration()
    
    # Print summary
    tester.print_summary()

if __name__ == "__main__":
    asyncio.run(main())