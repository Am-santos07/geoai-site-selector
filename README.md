# GeoAI Site Selector: Nairobi Retail & Micro-Hub Expansion Engine

A repeatable Python spatial data science pipeline that ranks expansion zones for healthcare micro-hubs (pharmacies and clinics) across the **Nairobi urban core** (6 km radius covering CBD, Westlands, Kilimani, Upper Hill, Parklands, and Pangani).

**[View Live Interactive Map & Dashboard](https://am-santos07.github.io/geoai-site-selector/)** | **[Open Notebook on nbviewer](https://nbviewer.org/github/Am-santos07/geoai-site-selector/blob/main/notebooks/site_selection_workflow.ipynb)**

---

## Methodology & Problem Formulation

- **Spatial Indexing Unit:** H3 hexagonal grid at Resolution 8 (~460 m edge length, ~0.74 km² area), generating 140 equal-area analysis cells across the 113 km² study area in `EPSG:32737` (UTM Zone 37S).
- **Target Variable (`has_existing_hub`):** Binary presence of existing OpenStreetMap pharmacies and clinics (`amenity=pharmacy|clinic`, 509 locations), used as revealed-preference labels for commercially viable micro-hub zones.
- **Demand & Catchment Features:** Instead of Euclidean circular buffers, the pipeline traces **10-minute pedestrian walking isochrones** (750 m reach at 4.5 km/h) along the OSM walkable street network (`OSMnx` + `NetworkX`) from each hexagon centroid. Within each walking catchment, it aggregates counts of:
  - Healthcare agglomeration anchors (`amenity=hospital`, 161 features)
  - Financial anchors (`amenity=bank|atm|mobile_money`, 375 features)
  - Retail anchors (`shop=supermarket|mall|convenience`, 265 features)
  - Public transit access (`highway=bus_stop`, `public_transport=platform|station`, 193 features)
- **Spatially Blocked Machine Learning:** A Random Forest classifier predicts site suitability scores (`[0, 1]`) using 5-fold spatial K-Means cross-validation (`GroupKFold`) so neighboring hexagons do not leak across training and test splits.
- **Anti-Cannibalization Filter:** Candidate hexagons must sit at least **800 m** from the nearest existing pharmacy or clinic (`sjoin_nearest`) to qualify as whitespace expansion sites.

---

## Key Results (Nairobi Urban Core)

- **Spatial Cross-Validation ROC-AUC:** `0.818`
- **Suitability Separation:** Existing hub cells average `0.840` vs. `0.340` for unserved cells
- **Whitespace Expansion Candidates:** `40` qualifying hexagons (`>= 800 m` from existing hubs)
- **Top Spatial Drivers (Gini Importance):**
  1. Hospital catchment count: `0.369`
  2. Financial anchor catchment count: `0.271`
  3. Retail anchor catchment count: `0.214`
  4. Transit stop catchment count: `0.147`

### Suitability Map & Top 10 Whitespace Candidates
![Nairobi AI Micro-Hub Suitability Map](data/processed/nairobi_suitability_map.png)

### Spatial Feature Importances
![Spatial Feature Importances](data/processed/feature_importance.png)

---

## Repository Structure

```text
geoai-site-selector/
├── index.html                              # GitHub Pages interactive map dashboard
├── requirements.txt                        # Locked Python dependencies
├── data/
│   ├── raw/                                # Local Overpass & OSM cache (gitignored)
│   └── processed/
│       ├── nairobi_site_inputs.gpkg        # Study boundary, H3 grid & raw OSM POI layers
│       ├── nairobi_scored_sites.gpkg       # Scored H3 grid & 10-min network isochrones
│       ├── nairobi_decision_map.html       # Interactive Folium suitability map
│       ├── nairobi_suitability_map.png     # Static choropleth map of top candidates
│       └── feature_importance.png          # Random Forest feature importance chart
├── notebooks/
│   └── site_selection_workflow.ipynb       # End-to-end execution, validation & visual inspection
└── src/
    ├── acquisition.py                      # Cached OSMnx data fetching & H3 grid generation
    ├── features.py                         # Pedestrian network isochrones & spatial feature joins
    ├── model.py                            # Spatial K-Means CV & Random Forest suitability scorer
    └── visualize.py                        # Matplotlib charts & Folium interactive map builder
