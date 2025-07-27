"""
FLNG Operations Analytics Platform - FIXED VERSION
Main Application Entry Point with Real API Integration
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import yaml
import os
from typing import Dict, List, Tuple
import asyncio
import sys
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')
import time

# Add src to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

# Import custom modules
try:
    from data_collection.weather_api_fixed import MarineWeatherCollector, MarineWeatherData
    from analysis.weather_window import SafetyAnalyzer, WeatherWindowAnalyzer, OperationalStatus
except ImportError as e:
    st.error(f"Import error: {e}")
    st.error("Please ensure all modules are in the correct directories.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="FLNG Operations Analytics",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional UI
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        background-color: rgba(30, 30, 30, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
    .plot-container {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .status-safe {
        background: linear-gradient(45deg, #00ff00, #88ff00);
        color: black;
        padding: 10px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
    .status-caution {
        background: linear-gradient(45deg, #ffaa00, #ffdd00);
        color: black;
        padding: 10px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
    .status-restricted {
        background: linear-gradient(45deg, #ff6600, #ff9900);
        color: white;
        padding: 10px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
    .status-suspended {
        background: linear-gradient(45deg, #ff0000, #cc0000);
        color: white;
        padding: 10px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@dataclass
class SafetyThresholds:
    """Safety thresholds for FLNG operations"""
    wind_speed_normal: float = 15.0  # m/s
    wind_speed_caution: float = 20.0
    wind_speed_critical: float = 25.0
    wave_height_normal: float = 2.0  # meters
    wave_height_caution: float = 3.0
    wave_height_critical: float = 4.0
    wave_period_min: float = 6.0  # seconds
    wave_period_max: float = 15.0
    visibility_min: float = 1000  # meters
    current_speed_max: float = 2.0  # knots

class FLNGAnalytics:
    """Main analytics class"""
    
    def __init__(self):
        self.collector = MarineWeatherCollector()
        self.safety_analyzer = SafetyAnalyzer()
        self.window_analyzer = WeatherWindowAnalyzer()
    
    @st.cache_data(ttl=300)  # Cache for 5 minutes
    def _load_real_data(_self, region: str, hours_back: int = 24) -> pd.DataFrame:
        """Load real data from APIs with caching"""
        try:
            # Try to load from cache first
            cache_file = f"data/cache/recent_{region}_{hours_back}h.parquet"
            if os.path.exists(cache_file):
                # Check if cache is recent (less than 1 hour old)
                if (datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file))).seconds < 3600:
                    cached_data = pd.read_parquet(cache_file)
                    if not cached_data.empty:
                        return cached_data
            
            # Fetch new data
            end_time = datetime.now()
            start_time = end_time - timedelta(hours=hours_back)
            
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            data = loop.run_until_complete(
                _self.collector.collect_region_data(region, start_time, end_time)
            )
            loop.close()
            
            if not data.empty:
                # Save to cache
                os.makedirs("data/cache", exist_ok=True)
                data.to_parquet(cache_file)
                return data
            else:
                # Fallback to sample data if API fails
                return _self._generate_sample_data(region, hours_back)
                
        except Exception as e:
            st.warning(f"API error: {e}. Using sample data.")
            return _self._generate_sample_data(region, hours_back)
    
    def _generate_sample_data(self, region: str, hours_back: int) -> pd.DataFrame:
        """Generate realistic sample data as fallback"""
        dates = pd.date_range(end=datetime.now(), periods=hours_back, freq='H')
        
        # Base parameters with realistic patterns
        data_list = []
        np.random.seed(42)
        
        for i, date in enumerate(dates):
            # Simulate diurnal and seasonal patterns
            hour_factor = np.sin((date.hour - 6) * np.pi / 12) * 0.3
            day_factor = np.sin(date.dayofyear * 2 * np.pi / 365) * 0.2
            weather_factor = np.random.normal(0, 0.1)
            
            # Base conditions
            wind_base = 10 + hour_factor * 5 + day_factor * 3 + weather_factor * 5
            wave_base = 1.5 + hour_factor * 0.8 + day_factor * 0.5 + weather_factor * 0.5
            
            data_point = {
                'timestamp': date,
                'latitude': 35.5,
                'longitude': 139.8,
                'location_name': region,
                'wind_speed_10m': max(0, wind_base + np.random.normal(0, 2)),
                'wind_direction_10m': np.random.uniform(0, 360),
                'wind_gust_10m': 0,
                'wave_height_significant': max(0, wave_base + np.random.normal(0, 0.3)),
                'wave_height_max': 0,
                'wave_period_mean': np.random.uniform(6, 12),
                'wave_period_peak': 0,
                'wave_direction_mean': np.random.uniform(0, 360),
                'swell_height_primary': max(0, wave_base * 0.6 + np.random.normal(0, 0.2)),
                'swell_period_primary': np.random.uniform(10, 15),
                'swell_direction_primary': np.random.uniform(0, 360),
                'wind_wave_height': max(0, wave_base * 0.4 + np.random.normal(0, 0.1)),
                'wind_wave_period': np.random.uniform(5, 8),
                'wind_wave_direction': np.random.uniform(0, 360),
                'current_speed_surface': np.random.uniform(0, 2),
                'current_direction_surface': np.random.uniform(0, 360),
                'pressure_msl': 1013 + np.random.normal(0, 10),
                'temperature_air': 20 + day_factor * 10 + np.random.normal(0, 2),
                'humidity_relative': 70 + np.random.normal(0, 10),
                'visibility': np.random.uniform(2000, 10000),
                'precipitation_rate': 0,
                'sea_surface_temperature': 20 + day_factor * 5,
                'data_source': 'sample_data',
                'quality_flag': 1
            }
            data_list.append(data_point)
        
        return pd.DataFrame(data_list)

def create_operational_heatmap(data: pd.DataFrame, temporal_type: str = 'hourly') -> go.Figure:
    """Create operational heatmap visualization"""
    
    if temporal_type == 'hourly':
        # Hour of day vs day of week
        data_copy = data.copy()
        data_copy['hour'] = pd.to_datetime(data_copy['timestamp']).dt.hour
        data_copy['day_name'] = pd.to_datetime(data_copy['timestamp']).dt.day_name()
        
        pivot_data = data_copy.pivot_table(
            values='safety_score',
            index='hour',
            columns='day_name',
            aggfunc='mean'
        )
        
        # Ensure proper day order
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot_data = pivot_data.reindex(columns=[d for d in day_order if d in pivot_data.columns])
        
        x_label = "Day of Week"
        y_label = "Hour of Day"
        
    elif temporal_type == 'daily':
        # Day of month vs month
        data_copy = data.copy()
        data_copy['day'] = pd.to_datetime(data_copy['timestamp']).dt.day
        data_copy['month_name'] = pd.to_datetime(data_copy['timestamp']).dt.month_name()
        
        pivot_data = data_copy.pivot_table(
            values='safety_score',
            index='day',
            columns='month_name',
            aggfunc='mean'
        )
        x_label = "Month"
        y_label = "Day of Month"
        
    else:  # weekly
        data_copy = data.copy()
        data_copy['week'] = pd.to_datetime(data_copy['timestamp']).dt.isocalendar().week
        data_copy['year'] = pd.to_datetime(data_copy['timestamp']).dt.year
        
        pivot_data = data_copy.pivot_table(
            values='safety_score',
            index='week',
            columns='year',
            aggfunc='mean'
        )
        x_label = "Year"
        y_label = "Week of Year"
    
    # Create heatmap with FLNG-specific colorscale
    safety_colorscale = [
        [0, '#1a0000'],      # Dark red - Suspended
        [0.4, '#ff0000'],    # Red - Restricted  
        [0.6, '#ff6600'],    # Orange - Restricted
        [0.8, '#ffaa00'],    # Yellow - Caution
        [1.0, '#00ff00']     # Green - Safe
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot_data.values,
        x=pivot_data.columns,
        y=pivot_data.index,
        colorscale=safety_colorscale,
        colorbar=dict(
            title=dict(
                text="Safety<br>Score",
                side="right"
            ),
            tickmode="array",
            tickvals=[0, 20, 40, 60, 80, 100],
            ticktext=["0", "20", "40", "60", "80", "100"],
            x=1.02
        ),
        text=np.round(pivot_data.values, 1),
        texttemplate='%{text}',
        textfont={"size": 10},
        hoverongaps=False,
        hovertemplate='%{x}<br>%{y}<br>Score: %{z:.1f}<extra></extra>',
        zmin=0,
        zmax=100
    ))
    
    fig.update_layout(
        title=f"FLNG Operational Safety Score - {temporal_type.capitalize()} View",
        xaxis_title=x_label,
        yaxis_title=y_label,
        height=500,
        template="plotly_dark",
        font=dict(size=12)
    )
    
    return fig

def create_wind_wave_scatter(data: pd.DataFrame, thresholds: SafetyThresholds) -> go.Figure:
    """Create wind-wave scatter diagram with safety zones"""
    
    fig = go.Figure()
    
    # Add scatter plot
    fig.add_trace(go.Scatter(
        x=data['wind_speed_10m'],
        y=data['wave_height_significant'],
        mode='markers',
        marker=dict(
            size=8,
            color=data['safety_score'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Safety Score"),
            cmin=0,
            cmax=100
        ),
        text=[f"Score: {score:.1f}<br>Time: {ts}" for score, ts in 
              zip(data['safety_score'], data['timestamp'])],
        hovertemplate='Wind: %{x:.1f} m/s<br>Wave: %{y:.1f} m<br>%{text}<extra></extra>'
    ))
    
    # Add safety threshold lines
    fig.add_vline(x=thresholds.wind_speed_normal, line_dash="dash", 
                  line_color="yellow", annotation_text="Normal Wind")
    fig.add_vline(x=thresholds.wind_speed_caution, line_dash="dash", 
                  line_color="orange", annotation_text="Caution Wind")
    fig.add_vline(x=thresholds.wind_speed_critical, line_dash="dash", 
                  line_color="red", annotation_text="Critical Wind")
    
    fig.add_hline(y=thresholds.wave_height_normal, line_dash="dash", 
                  line_color="yellow", annotation_text="Normal Wave")
    fig.add_hline(y=thresholds.wave_height_caution, line_dash="dash", 
                  line_color="orange", annotation_text="Caution Wave")
    fig.add_hline(y=thresholds.wave_height_critical, line_dash="dash", 
                  line_color="red", annotation_text="Critical Wave")
    
    fig.update_layout(
        title="Wind Speed vs Wave Height - Safety Assessment",
        xaxis_title="Wind Speed (m/s)",
        yaxis_title="Significant Wave Height (m)",
        height=600,
        template="plotly_dark",
        showlegend=False
    )
    
    return fig

def create_forecast_chart(data: pd.DataFrame) -> go.Figure:
    """Create forecast timeline chart"""
    
    fig = go.Figure()
    
    # Safety score line
    fig.add_trace(go.Scatter(
        x=data['timestamp'],
        y=data['safety_score'],
        mode='lines+markers',
        name='Safety Score',
        line=dict(color='#00ff00', width=3),
        marker=dict(size=6)
    ))
    
    # Add threshold lines
    fig.add_hline(y=80, line_dash="dash", line_color="green", 
                 annotation_text="Safe (80%)")
    fig.add_hline(y=60, line_dash="dash", line_color="orange", 
                 annotation_text="Caution (60%)")
    fig.add_hline(y=40, line_dash="dash", line_color="red", 
                 annotation_text="Restricted (40%)")
    
    # Add weather parameters as secondary traces
    fig.add_trace(go.Scatter(
        x=data['timestamp'],
        y=data['wind_speed_10m'] * 2,  # Scale for visibility
        mode='lines',
        name='Wind Speed (×2)',
        line=dict(color='cyan', width=2),
        yaxis='y2'
    ))
    
    fig.add_trace(go.Scatter(
        x=data['timestamp'],
        y=data['wave_height_significant'] * 20,  # Scale for visibility
        mode='lines',
        name='Wave Height (×20)',
        line=dict(color='blue', width=2),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title="Operational Conditions Forecast",
        xaxis_title="Date/Time",
        yaxis_title="Safety Score (%)",
        yaxis2=dict(
            title="Weather Parameters (scaled)",
            overlaying='y',
            side='right'
        ),
        height=500,
        template="plotly_dark",
        yaxis=dict(range=[0, 100]),
        legend=dict(x=0.02, y=0.98)
    )
    
    return fig

# Main Streamlit App
def main():
    """Main application"""
    
    # Header
    st.title("🚢 FLNG Operations Analytics Platform")
    st.markdown("### Real-time Weather Window Analysis for LNG/FLNG Operations")
    
    # Initialize analytics
    analytics = FLNGAnalytics()
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Region selection
        region = st.selectbox(
            "Select Region",
            ["Tokyo Bay", "Osaka Bay", "Nagoya", "Yokohama", "Kobe", "Sendai Bay", "Kagoshima Bay"]
        )
        
        # Data source selection
        st.subheader("📡 Data Source")
        use_real_data = st.checkbox("Use Real API Data", value=True, 
                                   help="Uncheck to use sample data if APIs are unavailable")
        
        if use_real_data:
            hours_back = st.slider("Hours of Historical Data", 6, 48, 24)
        else:
            hours_back = st.slider("Hours of Sample Data", 6, 168, 48)
        
        # Threshold adjustment
        st.subheader("🛡️ Safety Thresholds")
        
        with st.expander("Wind Thresholds"):
            wind_normal = st.slider("Wind Speed - Normal (m/s)", 10.0, 20.0, 15.0, 0.5)
            wind_caution = st.slider("Wind Speed - Caution (m/s)", 15.0, 25.0, 20.0, 0.5)
            wind_critical = st.slider("Wind Speed - Critical (m/s)", 20.0, 30.0, 25.0, 0.5)
        
        with st.expander("Wave Thresholds"):
            wave_normal = st.slider("Wave Height - Normal (m)", 1.0, 3.0, 2.0, 0.1)
            wave_caution = st.slider("Wave Height - Caution (m)", 2.0, 4.0, 3.0, 0.1)
            wave_critical = st.slider("Wave Height - Critical (m)", 3.0, 5.0, 4.0, 0.1)
        
        # Update thresholds
        thresholds = SafetyThresholds(
            wind_speed_normal=wind_normal,
            wind_speed_caution=wind_caution,
            wind_speed_critical=wind_critical,
            wave_height_normal=wave_normal,
            wave_height_caution=wave_caution,
            wave_height_critical=wave_critical
        )
        
        # Display options
        st.subheader("🎛️ Display Options")
        auto_refresh = st.checkbox("Auto Refresh (5 min)", value=False)
        show_debug = st.checkbox("Show Debug Info", value=False)
    
    # Load data
    with st.spinner(f"🌊 Loading marine weather data for {region}..."):
        if use_real_data:
            data = analytics._load_real_data(region, hours_back)
        else:
            data = analytics._generate_sample_data(region, hours_back)
    
    if data.empty:
        st.error("❌ No data available. Please check your internet connection or try sample data.")
        st.stop()
    
    # Calculate safety scores
    with st.spinner("🧮 Analyzing safety conditions..."):
        # Update safety analyzer with custom thresholds
        analytics.safety_analyzer.thresholds['wind_speed']['normal'] = wind_normal
        analytics.safety_analyzer.thresholds['wind_speed']['caution'] = wind_caution  
        analytics.safety_analyzer.thresholds['wind_speed']['critical'] = wind_critical
        analytics.safety_analyzer.thresholds['wave_height']['normal'] = wave_normal
        analytics.safety_analyzer.thresholds['wave_height']['caution'] = wave_caution
        analytics.safety_analyzer.thresholds['wave_height']['critical'] = wave_critical
        
        # Analyze weather data
        analyzed_data = analytics.window_analyzer.analyze_weather_data(data)
        
        # Get current status
        if not analyzed_data.empty:
            current_status = analytics.window_analyzer.get_current_status(analyzed_data, region)
        else:
            current_status = None
    
    # Display current conditions
    st.header("🌊 Current Conditions")
    
    if current_status and not analyzed_data.empty:
        current_data = analyzed_data.iloc[-1]
        
        # Status display
        status_css_class = f"status-{current_status.status.lower()}"
        st.markdown(f'<div class="{status_css_class}">🚨 {current_status.status}</div>', 
                   unsafe_allow_html=True)
        
        # Metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                "🎯 Safety Score",
                f"{current_status.score:.1f}%",
                delta=f"{current_status.score - 70:.1f}%" if current_status.score != 70 else None
            )
        
        with col2:
            st.metric(
                "💨 Wind Speed",
                f"{current_status.wind_speed:.1f} m/s",
                delta=f"Dir: {current_data.get('wind_direction_10m', 0):.0f}°"
            )
        
        with col3:
            st.metric(
                "🌊 Wave Height",
                f"{current_status.wave_height:.1f} m",
                delta=f"Period: {current_status.wave_period:.1f}s"
            )
        
        with col4:
            st.metric(
                "👁️ Visibility", 
                f"{current_status.visibility/1000:.1f} km",
                delta="Good" if current_status.visibility > 2000 else "Poor"
            )
        
        with col5:
            st.metric(
                "🌊 Current",
                f"{current_status.current_speed:.1f} kts",
                delta=f"Dir: {current_data.get('current_direction_surface', 0):.0f}°"
            )
        
        # Alerts
        if current_status.status == "SUSPENDED":
            st.error("🚨 **SUSPENDED**: Operations must cease immediately!")
        elif current_status.status == "RESTRICTED":
            st.warning("⚠️ **RESTRICTED**: Limited operations only with enhanced monitoring.")
        elif current_status.status == "CAUTION":
            st.warning("🟡 **CAUTION**: Conditions approaching limits. Increased vigilance required.")
        else:
            st.success("✅ **SAFE**: Conditions within operational parameters.")
        
        # Recommendations
        if current_status.recommendations:
            with st.expander("📋 Operational Recommendations"):
                for rec in current_status.recommendations:
                    st.write(f"• {rec}")
    
    else:
        st.warning("⚠️ No current status data available")
    
    # Main analysis tabs
    st.header("📊 Operational Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["🔥 Heatmaps", "📈 Scatter Analysis", "⏰ Temporal Trends", "🔮 Forecast"])
    
    with tab1:
        st.subheader("Weather Window Heatmaps")
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            heatmap_type = st.radio(
                "Select View",
                ["Hourly", "Daily", "Weekly"],
                key="heatmap_radio"
            )
            
            st.info(f"📊 Showing {heatmap_type.lower()} patterns")
        
        with col2:
            if not analyzed_data.empty:
                heatmap_fig = create_operational_heatmap(analyzed_data, heatmap_type.lower())
                st.plotly_chart(heatmap_fig, use_container_width=True)
            else:
                st.warning("No data for heatmap")
    
    with tab2:
        st.subheader("Wind-Wave Correlation Analysis")
        
        if not analyzed_data.empty:
            scatter_fig = create_wind_wave_scatter(analyzed_data, thresholds)
            st.plotly_chart(scatter_fig, use_container_width=True)
            
            # Statistics
            col1, col2, col3, col4 = st.columns(4)
            
            safe_count = len(analyzed_data[analyzed_data['safety_score'] >= 80])
            total_count = len(analyzed_data)
            safe_percentage = (safe_count / total_count) * 100 if total_count > 0 else 0
            
            with col1:
                st.metric("🟢 Safe Operations", f"{safe_percentage:.1f}%")
            with col2:
                st.metric("💨 Avg Wind", f"{analyzed_data['wind_speed_10m'].mean():.1f} m/s")
            with col3:
                st.metric("🌊 Avg Waves", f"{analyzed_data['wave_height_significant'].mean():.1f} m")
            with col4:
                st.metric("📊 Data Points", f"{total_count}")
        else:
            st.warning("No data for scatter analysis")
    
    with tab3:
        st.subheader("Temporal Analysis")
        
        if not analyzed_data.empty:
            # Find operational windows
            windows = analytics.window_analyzer.find_operational_windows(analyzed_data, min_score=60)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**⭐ Operational Windows Found:**")
                if windows:
                    for i, window in enumerate(windows[:5]):
                        st.write(f"🕐 **Window {i+1}:** {window.start.strftime('%m/%d %H:%M')} - {window.end.strftime('%m/%d %H:%M')}")
                        st.write(f"   Duration: {window.duration_hours:.1f}h, Score: {window.average_score:.1f}%")
                else:
                    st.write("❌ No windows found in current period")
            
            with col2:
                # Statistics
                stats = analytics.window_analyzer.generate_statistics(analyzed_data)
                st.markdown("**📈 Statistics:**")
                st.write(f"🟢 Safe Time: {stats.get('safe_percentage', 0):.1f}%")
                st.write(f"🟡 Operational Time: {stats.get('operational_percentage', 0):.1f}%") 
                st.write(f"📊 Average Score: {stats.get('average_score', 0):.1f}")
                if 'best_hours' in stats:
                    st.write(f"⭐ Best Hours: {', '.join(map(str, stats['best_hours']))}:00")
        else:
            st.warning("No data for temporal analysis")
    
    with tab4:
        st.subheader("Forecast Analysis")
        
        if not analyzed_data.empty:
            # Create forecast chart
            forecast_fig = create_forecast_chart(analyzed_data)
            st.plotly_chart(forecast_fig, use_container_width=True)
            
            # Forecast summary
            if len(analyzed_data) > 12:  # At least 12 hours of data
                future_data = analyzed_data.tail(24)  # Last 24 hours as "forecast"
                safe_hours = len(future_data[future_data['safety_score'] >= 80])
                operational_hours = len(future_data[future_data['safety_score'] >= 60])
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("🟢 Safe Hours (Next 24h)", f"{safe_hours}/24")
                with col2:
                    st.metric("🟡 Operational Hours (Next 24h)", f"{operational_hours}/24")
        else:
            st.warning("Insufficient data for forecast")
    
    # Debug information
    if show_debug:
        with st.expander("🔧 Debug Information"):
            st.write("**Data Info:**")
            if not data.empty:
                st.write(f"- Shape: {data.shape}")
                st.write(f"- Columns: {list(data.columns)}")
                st.write(f"- Data sources: {data['data_source'].unique()}")
                st.write(f"- Time range: {data['timestamp'].min()} to {data['timestamp'].max()}")
                
                st.write("**Sample Data:**")
                st.dataframe(data.head())
                
                if 'safety_score' in data.columns:
                    st.write("**Safety Score Distribution:**")
                    st.bar_chart(pd.cut(data['safety_score'], bins=[0, 40, 60, 80, 100]).value_counts())
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #888;'>
            <p>🚢 FLNG Operations Analytics Platform v2.0 | 
            Data sources: Open-Meteo, StormGlass, JMA | 
            📊 Real-time marine weather analysis</p>
            <p>⚠️ For operational planning only. Always consult qualified marine personnel for actual operations.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(300)  # 5 minutes
        st.rerun()

if __name__ == "__main__":
    main()