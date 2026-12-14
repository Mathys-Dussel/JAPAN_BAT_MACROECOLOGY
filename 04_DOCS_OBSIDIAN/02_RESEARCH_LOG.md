# 📓 Research Log — Analyses & Decisions

## 2026-12-14 — SDM Pipeline Structuring & Git Setup
- **Action**: Isolated Git repository inside `JAPAN_BAT_MACROECOLOGY`, standardized paths with `here::here()`, and separated `RAW` vs. `PROCESSED` data directories.
- **Current Parameters**:
  - Spatial thinning: `10 km` (`GeoThinneR`, `method = "distance"`, `seed = 42`).
  - Environmental extent: East Asia (`100°E–155°E`, `15°N–58°N`), `5 arc-min` resolution.
  - Collinearity filtering: `vifstep(th = 10)` on `10,000` random background points $\rightarrow$ `ENV_ASIA_5M_VIF10.tif`.
- **Pilot Run**: Initial `maxnet` (`cloglog`) model verified on *Pipistrellus abramus*.


