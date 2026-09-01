# FLNG Operations Analytics — Architecture Overview

**Repository:** [leosand/flng-operations-analytics](https://github.com/leosand/flng-operations-analytics)  
**Purpose:** Analytics for optimal weather windows in LNG transfer operations on FLNG platforms using weather, AIS, and OCIMF safety scores.

---

## High-level components

1. **Data ingestion**
   - **Weather data:** Forecasts and reanalysis (e.g., wind, waves, currents, visibility).
   - **AIS data:** Vessel positions, headings, speeds for FLNG and off-take vessels.
   - **Safety scores:** OCIMF or similar safety metrics and operational constraints.

2. **Preprocessing**
   - Temporal alignment of weather, AIS, and safety data.
   - Quality checks (missing data, outliers, sensor gaps).
   - Feature engineering (e.g., significant wave height thresholds, wind direction relative to berth).

3. **Scoring & optimization**
   - Compute operability indices or safety scores for candidate time windows.
   - Apply operational constraints (e.g., max wave height, wind limits, visibility).
   - Rank windows by safety, efficiency, and schedule compatibility.

4. **Dashboard & visualization**
   - Streamlit-based dashboard showing:
     - Time-series plots of weather and AIS.
     - Operability scores and recommended windows.
     - Alerts for approaching limit breaches.
   - Map views for vessel positions and trajectories if applicable.

5. **Persistence**
   - Store raw and processed data, scores, and recommendations in a database.
   - Maintain run metadata for traceability and audit.

6. **Alerting & reporting**
   - Generate alerts when conditions approach or exceed thresholds.
   - Export reports for planning meetings and operational logs.

---

## Data flow (text diagram)

```text
[Weather APIs]  [AIS Feeds]  [Safety Scores]
       ↓             ↓              ↓
     [Ingestion & Preprocessing]
              ↓
    [Feature Engineering]
              ↓
   [Scoring & Optimization]
              ↓
   [Dashboard / API / Reports]
              ↓
         [Database]
```

---

## Deployment topology

- **Containerized application** using Docker Compose:
  - `app` service: Python processing and Streamlit dashboard.
  - `db` service: PostgreSQL or similar.
  - Optional `ingestion` service for scheduled data pulls.
- **Scheduled runs** for data refresh and scoring, with on-demand analysis.

---

## Failure modes & mitigations

- **Data feed interruption** (weather/AIS provider downtime):
  - Degrade gracefully; show last known data and warn users.
- **Model or scoring errors:**
  - Validate against historical operations; allow manual override by operators.
- **Latency issues:**
  - Cache recent data; prioritize critical fields for real-time display.
- **Misinterpretation risk:**
  - Clear disclaimers: decision-support only, not authoritative safety guidance.

---

## Extension points

- Integrate with operational planning systems or scheduling tools.
- Add probabilistic forecasts and risk envelopes rather than single-point predictions.
- Support multi-site operations (multiple FLNGs or terminals).
- Add role-based access and audit logging for regulated environments.
