# src/visualize.py
from html import escape
from pathlib import Path
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd


def plot_feature_importance(importances: pd.Series, output_path: Path) -> None:
    """Save horizontal bar chart of Random Forest spatial feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    importances.plot(kind="barh", ax=ax, color="#2b5c8f")
    ax.set_title("Spatial Drivers of Retail / Micro-Hub Suitability")
    ax.set_xlabel("Feature Importance (Gini)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# AI-assisted: interactive Folium choropleth map for candidate site inspection
def build_decision_map(
    scored_gdf: gpd.GeoDataFrame,
    existing_hubs: gpd.GeoDataFrame,
    output_html: Path,
    top_n: int = 10,
) -> folium.Map:
    """Create an interactive Folium map highlighting AI suitability scores and top candidate hubs."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    scored_wgs84 = scored_gdf.to_crs("EPSG:4326")
    hubs_wgs84 = existing_hubs.to_crs("EPSG:4326")

    center = scored_wgs84.geometry.union_all().centroid
    m = folium.Map(
        location=[center.y, center.x],
        zoom_start=12,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Light Gray Base",
    )

    folium.Choropleth(
        geo_data=scored_wgs84.__geo_interface__,
        data=scored_wgs84,
        columns=["h3_id", "suitability_score"],
        key_on="feature.properties.h3_id",
        fill_color="YlGnBu",
        fill_opacity=0.65,
        line_opacity=0.2,
        legend_name="AI Site Suitability Score (0–1)",
    ).add_to(m)

    # Plot existing hubs with available OSM labels
    for _, row in hubs_wgs84.iterrows():
        pt = row.geometry.representative_point()
        raw_name = row.get("name")
        hub_name = (
            str(raw_name).strip()
            if pd.notna(raw_name) and str(raw_name).strip()
            else "Unnamed Facility"
        )
        raw_type = row.get("amenity")
        hub_type = (
            str(raw_type).replace("_", " ").title()
            if pd.notna(raw_type) and str(raw_type).strip()
            else "Pharmacy / Clinic"
        )
        hub_name = escape(hub_name)
        hub_type = escape(hub_type)
        hub_popup = f"<b>{hub_name}</b><br>Type: {hub_type}"
        folium.CircleMarker(
            location=[pt.y, pt.x],
            radius=5,
            color="#d95f02",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"{hub_name} ({hub_type})",
            popup=folium.Popup(hub_popup, max_width=240),
        ).add_to(m)

    # Highlight Top-N whitespace expansion recommendations
    top_candidates = scored_wgs84[scored_wgs84["expansion_candidate"]].nlargest(top_n, "suitability_score")
    for rank, (_, row) in enumerate(top_candidates.iterrows(), start=1):
        pt = row.geometry.centroid
        popup_html = (
            f"<b>Rank #{rank} Candidate ({row['h3_id']})</b><br>"
            f"Suitability Probability: {row['suitability_score']:.2f}<br>"
            f"Nearest Existing Clinic/Pharmacy: {row['dist_to_existing_m']:.0f} m<br>"
            f"10-Min Walk Anchors: {int(row['competitors_catchment_count'])} hospitals, "
            f"{int(row['finance_anchors_catchment_count'])} finance, "
            f"{int(row['retail_anchors_catchment_count'])} retail, "
            f"{int(row['transit_catchment_count'])} transit stops"
        )
        if "catchment_population" in row.index and pd.notna(row["catchment_population"]):
            popup_html += f"<br>Catchment Population: {row['catchment_population']:,.2f} people"
        folium.Marker(
            location=[pt.y, pt.x],
            popup=folium.Popup(popup_html, max_width=280),
            icon=folium.Icon(color="green", icon="star"),
        ).add_to(m)

    m.save(str(output_html))
    return m