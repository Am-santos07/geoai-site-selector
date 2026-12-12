# GeoAI Site Selector: Network-Constrained Retail & Micro-Hub Suitability Engine

An automated, repeatable geospatial decision-support pipeline built in Python to evaluate and rank optimal expansion locations for retail outlets and healthcare micro-hubs. The workflow combines H3 hexagonal spatial indexing, OpenStreetMap pedestrian network isochrones, and spatially cross-validated machine learning to identify high-demand, low-cannibalization "whitespace" zones.

## Project Structure

```text
geoai-site-selector/
├── data/
│   ├── raw/                  # Unprocessed spatial extracts (ignored in Git)
│   └── processed/            # Cleaned GeoPackages (.gpkg) & scored candidate grids
├── src/
│   ├── __init__.py
│   ├── acquisition.py        # OSM boundary, street network, POI fetching & H3 grid builder
│   ├── features.py           # Network-based walking isochrones & spatial join feature engineering
│   ├── model.py              # Spatial K-Means cross-validation & Random Forest suitability scorer
│   └── visualize.py          # Feature importance charts & interactive Folium decision maps
├── notebooks/
│   └── site_selection_workflow.ipynb   # End-to-end repeatable analysis & validation checks
├── .gitignore
├── requirements.txt
└── README.md
