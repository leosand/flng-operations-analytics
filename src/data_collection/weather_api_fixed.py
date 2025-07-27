"""
Weather and Ocean Data Collection Module - FIXED VERSION
Integrates multiple APIs for comprehensive marine weather data
"""

import asyncio
import aiohttp
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import json
import os
from dataclasses import dataclass, asdict
import logging
from functools import lru_cache
import yaml
import time
import requests
from aiohttp import ClientTimeout

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MarineWeatherData:
    """Comprehensive marine weather data structure"""
    timestamp: datetime
    latitude: float
    longitude: float
    location_name: str
    
    # Wind parameters
    wind_speed_10m: float  # m/s
    wind_direction_10m: float  # degrees
    wind_gust_10m: float  # m/s
    
    # Wave parameters
    wave_height_significant: float  # meters
    wave_height_max: float  # meters
    wave_period_mean: float  # seconds
    wave_period_peak: float  # seconds
    wave_direction_mean: float  # degrees
    
    # Swell parameters
    swell_height_primary: float  # meters
    swell_period_primary: float  # seconds
    swell_direction_primary: float  # degrees
    swell_height_secondary: Optional[float] = None
    swell_period_secondary: Optional[float] = None
    swell_direction_secondary: Optional[float] = None
    
    # Wind wave parameters
    wind_wave_height: float = 0.0  # meters
    wind_wave_period: float = 0.0  # seconds
    wind_wave_direction: float = 0.0  # degrees
    
    # Ocean currents
    current_speed_surface: float = 0.0  # m/s
    current_direction_surface: float = 0.0  # degrees
    
    # Atmospheric parameters
    pressure_msl: float = 1013.0  # hPa
    temperature_air: float = 20.0  # Celsius
    humidity_relative: float = 70.0  # percentage
    visibility: float = 10000.0  # meters
    precipitation_rate: float = 0.0  # mm/hr
    
    # Sea state
    sea_surface_temperature: float = 20.0  # Celsius
    sea_surface_salinity: float = 35.0  # PSU
    
    # Data quality
    data_source: str = ""
    quality_flag: int = 1  # 1=good, 2=questionable, 3=bad
    
    def to_dict(self) -> Dict:
        """Convert to dictionary with ISO timestamp"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data

class MarineWeatherAPI:
    """Base class for marine weather API integration"""
    
    def __init__(self, api_config: Dict):
        self.api_key = api_config.get('api_key', '')
        self.base_url = api_config.get('base_url', '')
        self.rate_limit = api_config.get('rate_limit_per_hour', 10) / 3600  # per second
        self.last_request_time = 0
        self.cache_dir = "data/cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        self.session = None
    
    async def _rate_limit_wait(self):
        """Implement rate limiting"""
        if self.rate_limit <= 0:
            return
            
        current_time = time.time()
        time_since_last_request = current_time - self.last_request_time
        min_interval = 1.0 / self.rate_limit
        
        if time_since_last_request < min_interval:
            await asyncio.sleep(min_interval - time_since_last_request)
        
        self.last_request_time = time.time()
    
    async def get_session(self):
        """Get or create HTTP session"""
        if self.session is None or self.session.closed:
            timeout = ClientTimeout(total=30, connect=10)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session
    
    async def close_session(self):
        """Close HTTP session"""
        if self.session and not self.session.closed:
            await self.session.close()

class OpenMeteoMarineAPI(MarineWeatherAPI):
    """Open-Meteo Marine Weather API integration - FREE"""
    
    def __init__(self):
        super().__init__({
            'base_url': 'https://marine-api.open-meteo.com/v1/marine',
            'rate_limit_per_hour': 10000
        })
    
    async def fetch_data(self, lat: float, lon: float,
                        start_time: datetime, end_time: datetime) -> List[MarineWeatherData]:
        """Fetch marine weather data from Open-Meteo"""
        
        await self._rate_limit_wait()
        
        params = {
            'latitude': lat,
            'longitude': lon,
            'hourly': [
                'wave_height', 'wave_direction', 'wave_period',
                'wind_wave_height', 'wind_wave_direction', 'wind_wave_period',
                'swell_wave_height', 'swell_wave_direction', 'swell_wave_period'
            ],
            'timezone': 'auto',
            'start_date': start_time.strftime('%Y-%m-%d'),
            'end_date': end_time.strftime('%Y-%m-%d'),
            'format': 'json'
        }
        
        try:
            session = await self.get_session()
            async with session.get(self.base_url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_response(data, lat, lon)
                else:
                    logger.error(f"Open-Meteo API error: {response.status}")
                    return []
        except Exception as e:
            logger.error(f"Error fetching Open-Meteo data: {e}")
            return []
    
    def _parse_response(self, data: Dict, lat: float, lon: float) -> List[MarineWeatherData]:
        """Parse Open-Meteo response into MarineWeatherData objects"""
        weather_data = []
        
        if 'hourly' not in data:
            logger.warning("No hourly data in Open-Meteo response")
            return weather_data
        
        hourly = data['hourly']
        times = pd.to_datetime(hourly['time'])
        
        for i in range(len(times)):
            try:
                # Safely get values with fallbacks
                wave_height = hourly.get('wave_height', [0])[i] if i < len(hourly.get('wave_height', [])) else 0
                wind_wave_height = hourly.get('wind_wave_height', [0])[i] if i < len(hourly.get('wind_wave_height', [])) else 0
                swell_height = hourly.get('swell_wave_height', [0])[i] if i < len(hourly.get('swell_wave_height', [])) else 0
                
                # Convert None to 0
                wave_height = wave_height if wave_height is not None else 0
                wind_wave_height = wind_wave_height if wind_wave_height is not None else 0
                swell_height = swell_height if swell_height is not None else 0
                
                weather = MarineWeatherData(
                    timestamp=times[i].to_pydatetime(),
                    latitude=lat,
                    longitude=lon,
                    location_name=f"{lat:.2f}N, {lon:.2f}E",
                    
                    # Wind (estimated from waves using empirical relationship)
                    wind_speed_10m=self._estimate_wind_from_waves(wind_wave_height),
                    wind_direction_10m=hourly.get('wind_wave_direction', [0])[i] if i < len(hourly.get('wind_wave_direction', [])) else 0,
                    wind_gust_10m=0,  # Not available in free API
                    
                    # Waves
                    wave_height_significant=wave_height,
                    wave_height_max=wave_height * 1.8 if wave_height else 0,
                    wave_period_mean=hourly.get('wave_period', [10])[i] if i < len(hourly.get('wave_period', [])) else 10,
                    wave_period_peak=hourly.get('wave_period', [10])[i] if i < len(hourly.get('wave_period', [])) else 10,
                    wave_direction_mean=hourly.get('wave_direction', [0])[i] if i < len(hourly.get('wave_direction', [])) else 0,
                    
                    # Swell
                    swell_height_primary=swell_height,
                    swell_period_primary=hourly.get('swell_wave_period', [12])[i] if i < len(hourly.get('swell_wave_period', [])) else 12,
                    swell_direction_primary=hourly.get('swell_wave_direction', [0])[i] if i < len(hourly.get('swell_wave_direction', [])) else 0,
                    
                    # Wind waves
                    wind_wave_height=wind_wave_height,
                    wind_wave_period=hourly.get('wind_wave_period', [8])[i] if i < len(hourly.get('wind_wave_period', [])) else 8,
                    wind_wave_direction=hourly.get('wind_wave_direction', [0])[i] if i < len(hourly.get('wind_wave_direction', [])) else 0,
                    
                    # Defaults for missing data
                    current_speed_surface=0.5,  # Typical current
                    visibility=5000,  # Typical visibility
                    pressure_msl=1013,
                    temperature_air=20,
                    
                    data_source='open_meteo',
                    quality_flag=1
                )
                weather_data.append(weather)
            except Exception as e:
                logger.error(f"Error parsing Open-Meteo data point {i}: {e}")
                continue
        
        return weather_data
    
    def _estimate_wind_from_waves(self, wind_wave_height: float) -> float:
        """Estimate wind speed from wind wave height using empirical relationship"""
        if wind_wave_height <= 0:
            return 5.0  # Calm conditions
        # Simplified relationship: U10 ≈ 6 * sqrt(Hs_wind)
        wind_speed = 6 * np.sqrt(wind_wave_height)
        return min(max(wind_speed, 0), 30.0)  # Cap at 30 m/s

class StormGlassAPI(MarineWeatherAPI):
    """StormGlass.io Marine Weather API - PREMIUM"""
    
    def __init__(self, api_config: Dict):
        super().__init__(api_config)
        self.base_url = 'https://api.stormglass.io/v2/weather/point'
        self.params = [
            'waveHeight', 'wavePeriod', 'waveDirection',
            'windSpeed', 'windDirection', 'windGust',
            'swellHeight', 'swellPeriod', 'swellDirection',
            'secondarySwellHeight', 'secondarySwellPeriod', 'secondarySwellDirection',
            'waterTemperature', 'currentSpeed', 'currentDirection',
            'airTemperature', 'pressure', 'humidity', 'visibility'
        ]
    
    async def fetch_data(self, lat: float, lon: float,
                        start_time: datetime, end_time: datetime) -> List[MarineWeatherData]:
        """Fetch comprehensive marine weather data from StormGlass"""
        
        await self._rate_limit_wait()
        
        headers = {
            'Authorization': self.api_key,
            'User-Agent': 'FLNG-Operations-Analytics/1.0'
        }
        
        params = {
            'lat': lat,
            'lng': lon,
            'params': ','.join(self.params),
            'start': int(start_time.timestamp()),
            'end': int(end_time.timestamp()),
            'source': 'noaa,dwd,icon'  # Multiple sources for better accuracy
        }
        
        try:
            session = await self.get_session()
            async with session.get(self.base_url, headers=headers, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_stormglass_response(data, lat, lon)
                elif response.status == 402:
                    logger.error("StormGlass API quota exceeded")
                    return []
                elif response.status == 401:
                    logger.error("StormGlass API authentication failed")
                    return []
                else:
                    logger.error(f"StormGlass API error: {response.status}")
                    return []
        except Exception as e:
            logger.error(f"Error fetching StormGlass data: {e}")
            return []
    
    def _parse_stormglass_response(self, data: Dict, lat: float, lon: float) -> List[MarineWeatherData]:
        """Parse StormGlass response into MarineWeatherData objects"""
        weather_data = []
        
        for hour_data in data.get('hours', []):
            try:
                # Extract values from the first available source
                def get_value(param: str, default: float = 0.0) -> float:
                    if param in hour_data:
                        sources = hour_data[param]
                        if isinstance(sources, dict) and sources:
                            return list(sources.values())[0] or default
                    return default
                
                timestamp_str = hour_data['time']
                # Handle different timestamp formats
                if timestamp_str.endswith('Z'):
                    timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                else:
                    timestamp = datetime.fromisoformat(timestamp_str)
                
                weather = MarineWeatherData(
                    timestamp=timestamp,
                    latitude=lat,
                    longitude=lon,
                    location_name=f"{lat:.2f}N, {lon:.2f}E",
                    
                    # Wind
                    wind_speed_10m=get_value('windSpeed'),
                    wind_direction_10m=get_value('windDirection'),
                    wind_gust_10m=get_value('windGust'),
                    
                    # Waves
                    wave_height_significant=get_value('waveHeight'),
                    wave_height_max=get_value('waveHeight') * 1.8,
                    wave_period_mean=get_value('wavePeriod', 8),
                    wave_period_peak=get_value('wavePeriod', 8),
                    wave_direction_mean=get_value('waveDirection'),
                    
                    # Swell
                    swell_height_primary=get_value('swellHeight'),
                    swell_period_primary=get_value('swellPeriod', 12),
                    swell_direction_primary=get_value('swellDirection'),
                    swell_height_secondary=get_value('secondarySwellHeight'),
                    swell_period_secondary=get_value('secondarySwellPeriod'),
                    swell_direction_secondary=get_value('secondarySwellDirection'),
                    
                    # Ocean
                    current_speed_surface=get_value('currentSpeed'),
                    current_direction_surface=get_value('currentDirection'),
                    sea_surface_temperature=get_value('waterTemperature', 20),
                    
                    # Atmospheric
                    pressure_msl=get_value('pressure', 1013),
                    temperature_air=get_value('airTemperature', 20),
                    humidity_relative=get_value('humidity', 70),
                    visibility=get_value('visibility', 10000),
                    
                    # Derived wind waves
                    wind_wave_height=get_value('waveHeight') * 0.6,  # Estimate
                    wind_wave_period=get_value('wavePeriod', 8) * 0.8,  # Estimate
                    wind_wave_direction=get_value('windDirection'),
                    
                    data_source='stormglass',
                    quality_flag=1
                )
                weather_data.append(weather)
            except Exception as e:
                logger.error(f"Error parsing StormGlass data point: {e}")
                continue
        
        return weather_data

class MarineWeatherCollector:
    """Main collector that aggregates data from multiple sources"""
    
    def __init__(self, config_path: str = "config/api_keys.yml"):
        self.config = self._load_config(config_path)
        self.apis = self._initialize_apis()
        self.japan_regions = {
            'Tokyo Bay': [(35.5, 139.8), (35.4, 139.9), (35.6, 139.7)],
            'Osaka Bay': [(34.5, 135.3), (34.4, 135.2), (34.6, 135.4)],
            'Nagoya': [(35.0, 136.9), (34.9, 136.8), (35.1, 137.0)],
            'Yokohama': [(35.4, 139.6), (35.3, 139.5), (35.5, 139.7)],
            'Kobe': [(34.7, 135.2), (34.6, 135.1), (34.8, 135.3)],
            'Sendai Bay': [(38.0, 141.5), (37.9, 141.4), (38.1, 141.6)],
            'Kagoshima Bay': [(31.5, 130.5), (31.4, 130.4), (31.6, 130.6)]
        }
        self.cache_dir = "data/cache"
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _load_config(self, config_path: str) -> Dict:
        """Load API configuration from YAML file"""
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    return yaml.safe_load(f)
            except Exception as e:
                logger.error(f"Error loading config: {e}")
                return {}
        else:
            logger.warning(f"Config file not found: {config_path}")
            return {}
    
    def _initialize_apis(self) -> Dict[str, MarineWeatherAPI]:
        """Initialize available APIs based on configuration"""
        apis = {}
        
        # Always include Open-Meteo (free)
        apis['open_meteo'] = OpenMeteoMarineAPI()
        logger.info("Initialized Open-Meteo API (free)")
        
        # StormGlass if API key available
        if 'stormglass' in self.config and self.config['stormglass'].get('api_key'):
            try:
                apis['stormglass'] = StormGlassAPI(self.config['stormglass'])
                logger.info("Initialized StormGlass API (premium)")
            except Exception as e:
                logger.error(f"Failed to initialize StormGlass API: {e}")
        
        logger.info(f"Available APIs: {list(apis.keys())}")
        return apis
    
    async def collect_region_data(self, region: str, 
                                 start_time: datetime,
                                 end_time: datetime,
                                 sources: List[str] = None) -> pd.DataFrame:
        """Collect weather data for a specific region from multiple sources"""
        
        if region not in self.japan_regions:
            logger.error(f"Unknown region: {region}")
            return pd.DataFrame()
        
        if sources is None:
            sources = list(self.apis.keys())
        
        all_data = []
        coordinates = self.japan_regions[region]
        
        # Limit time range to avoid too many requests
        if (end_time - start_time).days > 7:
            end_time = start_time + timedelta(days=7)
            logger.warning("Limited time range to 7 days to avoid rate limits")
        
        try:
            for source in sources:
                if source not in self.apis:
                    logger.warning(f"API source not available: {source}")
                    continue
                
                api = self.apis[source]
                logger.info(f"Fetching data from {source} for {region}")
                
                # Use only first coordinate to avoid rate limits
                lat, lon = coordinates[0]
                
                try:
                    data_points = await api.fetch_data(lat, lon, start_time, end_time)
                    
                    for data_point in data_points:
                        data_point.location_name = region
                        all_data.append(data_point)
                    
                    logger.info(f"Got {len(data_points)} data points from {source}")
                    
                except Exception as e:
                    logger.error(f"Error fetching {source} data: {e}")
                    continue
                
                # Close API session
                await api.close_session()
        
        except Exception as e:
            logger.error(f"Error in data collection: {e}")
        
        # Convert to DataFrame
        if all_data:
            df = pd.DataFrame([d.to_dict() for d in all_data])
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Remove duplicates and sort
            df = df.drop_duplicates(subset=['timestamp', 'latitude', 'longitude'])
            df = df.sort_values('timestamp')
            
            # Cache the data
            cache_file = os.path.join(self.cache_dir, 
                                    f"marine_data_{region}_{datetime.now().strftime('%Y%m%d_%H%M')}.parquet")
            try:
                df.to_parquet(cache_file)
                logger.info(f"Cached {len(df)} records to {cache_file}")
            except Exception as e:
                logger.warning(f"Could not cache data: {e}")
            
            return df
        else:
            logger.warning(f"No data collected for {region}")
            return pd.DataFrame()
    
    async def collect_current_conditions(self, region: str) -> pd.DataFrame:
        """Collect current conditions for a region"""
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=6)  # Last 6 hours
        
        return await self.collect_region_data(region, start_time, end_time)
    
    async def collect_forecast(self, region: str, hours: int = 48) -> pd.DataFrame:
        """Collect forecast data for a region"""
        start_time = datetime.now()
        end_time = start_time + timedelta(hours=hours)
        
        return await self.collect_region_data(region, start_time, end_time)

# Test function
async def test_apis():
    """Test API functionality"""
    collector = MarineWeatherCollector()
    
    # Test current conditions for Tokyo Bay
    logger.info("Testing current conditions for Tokyo Bay...")
    current_data = await collector.collect_current_conditions('Tokyo Bay')
    
    if not current_data.empty:
        logger.info(f"✅ Successfully collected {len(current_data)} current data points")
        logger.info(f"Columns: {list(current_data.columns)}")
        logger.info(f"Data sources: {current_data['data_source'].unique()}")
        return current_data
    else:
        logger.error("❌ No current data collected")
        return pd.DataFrame()

# Example usage
async def main():
    """Example usage of the marine weather collector"""
    
    # Test the APIs
    data = await test_apis()
    
    if not data.empty:
        print("\n📊 Sample Data:")
        print(data[['timestamp', 'wave_height_significant', 'wind_speed_10m', 
                   'wave_period_mean', 'data_source']].head())
        
        print(f"\n📈 Statistics:")
        print(f"Average wave height: {data['wave_height_significant'].mean():.2f} m")
        print(f"Average wind speed: {data['wind_speed_10m'].mean():.2f} m/s") 
        print(f"Average wave period: {data['wave_period_mean'].mean():.2f} s")
    
    # Close all sessions
    collector = MarineWeatherCollector()
    for api in collector.apis.values():
        await api.close_session()

if __name__ == "__main__":
    asyncio.run(main())