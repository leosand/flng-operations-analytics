# FLNG Operations Analytics — Data Provenance

**Repository:** [leosand/flng-operations-analytics](https://github.com/leosand/flng-operations-analytics)

---

## Primary data sources

1. **Weather data**
   - **Providers:** Public or commercial weather APIs (e.g., NOAA, ECMWF, commercial vendors).
   - **License:** Varies by provider; check terms for operational use and redistribution.
   - **Refresh cadence:** Typically hourly to sub-hourly for forecasts; reanalysis less frequent.
   - **Usage:** Wind, waves, currents, visibility, and other metocean parameters for operability scoring.

2. **AIS data**
   - **Providers:** AIS aggregators, coastal receivers, or commercial maritime data services.
   - **License:** Often commercial; verify usage rights for internal tools and any external sharing.
   - **Refresh cadence:** Near real-time (seconds to minutes) depending on source.
   - **Usage:** Vessel positions, headings, speeds for FLNG and off-take vessels.

3. **Safety scores & operational constraints**
   - **Providers:** OCIMF guidelines, company-specific operating limits, regulatory thresholds.
   - **License:** Internal or industry standards; treat as controlled documents.
   - **Usage:** Thresholds and scoring rules for safe transfer operations.

---

## Derived data

- **Aligned time series**
   - Weather, AIS, and safety data synchronized to common timestamps.
   - Document interpolation methods and handling of missing data.

- **Operability scores**
   - Computed indices reflecting safety and feasibility of operations over time windows.
   - Retain:
     - Scoring formula and weights
     - Model/version used
     - Input data references and timestamps

- **Recommended windows**
   - Time intervals ranked by operability, schedule fit, and constraints.
   - Each recommendation should reference:
     - Underlying data sources and time range
     - Scoring run ID and version
     - Assumptions and limitations

---

## Metadata & traceability

For each scoring run:

- Input data sources, versions, and time ranges.
- Scoring model version and configuration.
- Run timestamp and environment (container tag, commit SHA).
- Summary of recommendations and any alerts generated.

This supports:

- Auditing of operational decisions.
- Post-incident analysis and learning.
- Continuous improvement of scoring models.

---

## Limitations & caveats

- **Not authoritative:** Outputs are decision-support, not replacements for operator judgment or official safety systems.
- **Data quality:** Weather and AIS data can have gaps, delays, or errors.
- **Model validity:** Scoring models must be validated against local experience and updated as operations evolve.
- **Regulatory compliance:** Always adhere to company procedures and regulatory requirements over model suggestions.

---

## Attribution & compliance

- Comply with data-provider licenses for weather and AIS data.
- Treat safety scores and operating limits as controlled information; restrict access as needed.
- Include clear disclaimers in dashboards and reports:
  - "This tool provides advisory analytics only."
  - "Operational decisions must follow approved procedures and human judgment."
