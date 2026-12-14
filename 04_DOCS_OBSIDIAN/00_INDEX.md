# 🦇 Japan Bat Macroecology — Project Hub

## 🎯 Objective
Species Distribution Modeling (SDM / MaxEnt) and functional/acoustic guild analysis of Japanese chiropterans, combining occurrence records (GBIF, iNaturalist) with field bioacoustic validation.

## 🗺️ Navigation
- [Pipeline Protocols](01_PIPELINE_PROTOCOLS.md) — Methodological choices, parameters, and R workflow
- [Research Log](02_RESEARCH_LOG.md) — Chronological tracking of analyses and decisions
- `03_MEETINGS/` — Meeting minutes and project milestones
- `04_LITERATURE_NOTES/` — Paper summaries and key references

## 📂 Repository Architecture
- `01_DATA/RAW/` : Raw datasets (GBIF/iNat occurrences, WorldClim rasters) — *Git-ignored*
- `01_DATA/PROCESSED/` : Cleaned/thinned datasets (`GeoThinneR`) and VIF10 raster stacks
- `02_SCRIPTS/SDM/` :
  1. `NETTOYAGE_EXPLORATION.R` — GBIF/iNat merging, taxonomy harmonization, Japan spatial filtering
  2. `SPTHIN_MAXENT.R` — 10 km spatial thinning, VIF (< 10) variable selection, `maxnet` calibration
- `02_SCRIPTS/ACOUSTIC/` : Bioacoustic processing and call classification
- `03_RESULTS/` : Suitability maps, response curves, and evaluation metrics

## ✅ Next Steps
- [ ] Scale `maxnet` modeling across all Japanese bat species (loop / functional wrapper)
- [ ] Evaluate and tune models (`ENMeval`: AICc, AUC, Boyce index, spatial block cross-validation)
- [ ] Export prediction rasters and response curves to `03_RESULTS/SDM/`