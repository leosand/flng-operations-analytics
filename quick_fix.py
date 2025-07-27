#!/usr/bin/env python3
"""
Quick Fix Script - FLNG Operations Analytics
Corrige rapidement les erreurs Plotly et Streamlit
"""

import os
import re
from pathlib import Path

def fix_main_py():
    """Corrige les erreurs dans main.py"""
    main_file = Path("src/main.py")
    
    if not main_file.exists():
        print("❌ main.py non trouvé")
        return False
    
    print("🔧 Correction de main.py...")
    
    with open(main_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Fix 1: Corriger colorbar titleside -> title avec structure correcte
    old_colorbar = r'''colorbar=dict\(
            title="Safety<br>Score",
            titleside="right",
            tickmode="array",
            tickvals=\[0, 20, 40, 60, 80, 100\],
            ticktext=\["0", "20", "40", "60", "80", "100"\]
        \)'''
    
    new_colorbar = '''colorbar=dict(
            title=dict(
                text="Safety<br>Score",
                side="right"
            ),
            tickmode="array",
            tickvals=[0, 20, 40, 60, 80, 100],
            ticktext=["0", "20", "40", "60", "80", "100"],
            x=1.02
        )'''
    
    content = re.sub(old_colorbar, new_colorbar, content, flags=re.MULTILINE)
    
    # Fix 2: Corriger st.experimental_rerun -> st.rerun
    content = content.replace('st.experimental_rerun()', 'st.rerun()')
    
    # Fix 3: S'assurer que time est importé
    if 'import time' not in content:
        # Ajouter import time après les autres imports
        import_pattern = r'(import warnings\nwarnings\.filterwarnings\(\'ignore\'\))'
        replacement = r'\1\nimport time'
        content = re.sub(import_pattern, replacement, content)
    
    # Fix 4: Corriger la fonction de cache pour éviter les erreurs avec des DataFrames vides
    cache_pattern = r'(if \(datetime\.now\(\) - datetime\.fromtimestamp\(os\.path\.getmtime\(cache_file\)\)\)\.seconds < 3600:)\s*return pd\.read_parquet\(cache_file\)'
    cache_replacement = r'''\1
                    cached_data = pd.read_parquet(cache_file)
                    if not cached_data.empty:
                        return cached_data'''
    
    content = re.sub(cache_pattern, cache_replacement, content, flags=re.MULTILINE)
    
    # Écrire le fichier corrigé
    with open(main_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ main.py corrigé")
    return True

def fix_weather_api():
    """Vérifie et corrige weather_api_fixed.py si nécessaire"""
    api_file = Path("src/data_collection/weather_api_fixed.py")
    
    if not api_file.exists():
        print("⚠️ weather_api_fixed.py non trouvé")
        return False
    
    print("🔧 Vérification de weather_api_fixed.py...")
    
    with open(api_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Vérifier que les imports sont corrects
    if 'import aiohttp' not in content:
        print("❌ Import aiohttp manquant")
        return False
    
    print("✅ weather_api_fixed.py OK")
    return True

def create_minimal_main():
    """Crée une version minimale de main.py qui fonctionne"""
    print("🆘 Création d'une version minimale de main.py...")
    
    minimal_content = '''"""
FLNG Operations Analytics Platform - Version Minimale Fonctionnelle
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import sys
from dataclasses import dataclass
import warnings
import time
warnings.filterwarnings('ignore')

# Add src to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

# Page configuration
st.set_page_config(
    page_title="FLNG Operations Analytics",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

@dataclass
class SafetyThresholds:
    """Safety thresholds for FLNG operations"""
    wind_speed_normal: float = 15.0
    wind_speed_caution: float = 20.0
    wind_speed_critical: float = 25.0
    wave_height_normal: float = 2.0
    wave_height_caution: float = 3.0
    wave_height_critical: float = 4.0

def generate_sample_data(region: str, hours: int = 24) -> pd.DataFrame:
    """Generate sample data for demonstration"""
    dates = pd.date_range(end=datetime.now(), periods=hours, freq='H')
    
    data_list = []
    np.random.seed(42)
    
    for date in dates:
        # Simulate realistic patterns
        hour_factor = np.sin((date.hour - 6) * np.pi / 12) * 0.3
        day_factor = np.sin(date.dayofyear * 2 * np.pi / 365) * 0.2
        
        wind_base = 10 + hour_factor * 5 + day_factor * 3
        wave_base = 1.5 + hour_factor * 0.8 + day_factor * 0.5
        
        # Calculate safety score
        wind_speed = max(0, wind_base + np.random.normal(0, 2))
        wave_height = max(0, wave_base + np.random.normal(0, 0.3))
        
        # Simple safety score calculation
        score = 100
        if wind_speed > 25: score = 0
        elif wind_speed > 20: score -= (wind_speed - 20) * 10
        elif wind_speed > 15: score -= (wind_speed - 15) * 5
        
        if wave_height > 4: score = 0
        elif wave_height > 3: score -= (wave_height - 3) * 15
        elif wave_height > 2: score -= (wave_height - 2) * 7
        
        score = max(0, score)
        
        data_list.append({
            'timestamp': date,
            'location_name': region,
            'wind_speed_10m': wind_speed,
            'wave_height_significant': wave_height,
            'wave_period_mean': np.random.uniform(6, 12),
            'visibility': np.random.uniform(2000, 10000),
            'current_speed_surface': np.random.uniform(0, 2),
            'safety_score': score
        })
    
    return pd.DataFrame(data_list)

def create_simple_heatmap(data: pd.DataFrame) -> go.Figure:
    """Create a simple working heatmap"""
    if data.empty:
        return go.Figure()
    
    # Simple hourly pattern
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
    
    # Simple colorscale
    colorscale = [
        [0, '#ff0000'],    # Red
        [0.5, '#ffaa00'],  # Orange  
        [1.0, '#00ff00']   # Green
    ]
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot_data.values,
        x=pivot_data.columns,
        y=pivot_data.index,
        colorscale=colorscale,
        colorbar=dict(title="Safety Score"),
        text=np.round(pivot_data.values, 1),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='%{x}<br>%{y}<br>Score: %{z:.1f}<extra></extra>',
        zmin=0,
        zmax=100
    ))
    
    fig.update_layout(
        title="FLNG Operational Safety Score - Hourly Pattern",
        xaxis_title="Day of Week",
        yaxis_title="Hour of Day",
        height=500,
        template="plotly_dark"
    )
    
    return fig

def main():
    """Main application"""
    st.title("🚢 FLNG Operations Analytics Platform")
    st.markdown("### Analyse des Fenêtres Météorologiques pour Opérations LNG/FLNG")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        region = st.selectbox(
            "Sélectionner Région",
            ["Tokyo Bay", "Osaka Bay", "Nagoya", "Yokohama", "Kobe"]
        )
        
        hours_back = st.slider("Heures de Données", 6, 48, 24)
        
        thresholds = SafetyThresholds()
    
    # Load sample data
    with st.spinner("🌊 Chargement des données..."):
        data = generate_sample_data(region, hours_back)
    
    if data.empty:
        st.error("❌ Aucune donnée disponible")
        return
    
    # Current conditions
    st.header("🌊 Conditions Actuelles")
    
    current = data.iloc[-1]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 Score Sécurité", f"{current['safety_score']:.1f}%")
    
    with col2:
        st.metric("💨 Vent", f"{current['wind_speed_10m']:.1f} m/s")
    
    with col3:
        st.metric("🌊 Vagues", f"{current['wave_height_significant']:.1f} m")
    
    with col4:
        st.metric("👁️ Visibilité", f"{current['visibility']/1000:.1f} km")
    
    # Status
    if current['safety_score'] >= 80:
        st.success("✅ SAFE: Conditions dans les paramètres opérationnels")
    elif current['safety_score'] >= 60:
        st.warning("🟡 CAUTION: Surveillance renforcée requise")
    elif current['safety_score'] >= 40:
        st.warning("🟠 RESTRICTED: Opérations limitées seulement")
    else:
        st.error("🔴 SUSPENDED: Arrêt immédiat requis")
    
    # Analysis tabs
    st.header("📊 Analyse Opérationnelle")
    
    tab1, tab2 = st.tabs(["🔥 Heatmap", "📈 Données"])
    
    with tab1:
        st.subheader("Patterns Temporels")
        heatmap_fig = create_simple_heatmap(data)
        st.plotly_chart(heatmap_fig, use_container_width=True)
    
    with tab2:
        st.subheader("Données Brutes")
        st.dataframe(data.tail(10))
        
        # Statistics
        safe_count = len(data[data['safety_score'] >= 80])
        total_count = len(data)
        safe_percentage = (safe_count / total_count) * 100 if total_count > 0 else 0
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🟢 Heures Sûres", f"{safe_percentage:.1f}%")
        with col2:
            st.metric("💨 Vent Moyen", f"{data['wind_speed_10m'].mean():.1f} m/s")
        with col3:
            st.metric("🌊 Vagues Moyennes", f"{data['wave_height_significant'].mean():.1f} m")
    
    # Footer
    st.markdown("---")
    st.markdown("🚢 FLNG Operations Analytics Platform - Version Simplifiée Fonctionnelle")

if __name__ == "__main__":
    main()
'''
    
    # Écrire la version minimale
    main_file = Path("src/main_minimal.py")
    with open(main_file, 'w', encoding='utf-8') as f:
        f.write(minimal_content)
    
    print("✅ Version minimale créée: src/main_minimal.py")
    return True

def main():
    """Script principal de correction"""
    print("🔧 FLNG Operations Analytics - Correction Rapide")
    print("=" * 50)
    
    # Essayer de corriger main.py
    if fix_main_py():
        print("🎯 Correction de main.py réussie")
        
        # Vérifier les autres fichiers
        fix_weather_api()
        
        print("\n✅ CORRECTION TERMINÉE!")
        print("\n🚀 Pour lancer l'application:")
        print("   streamlit run src/main.py")
        print("\n🆘 Si problème persiste:")
        print("   streamlit run src/main_minimal.py")
        
    else:
        print("❌ Impossible de corriger main.py")
        print("🆘 Création d'une version de secours...")
        
        if create_minimal_main():
            print("\n✅ VERSION DE SECOURS CRÉÉE!")
            print("\n🚀 Lancer avec:")
            print("   streamlit run src/main_minimal.py")
        else:
            print("❌ Échec de la création de la version de secours")

if __name__ == "__main__":
    main()