import geopandas as gpd
from shapely.geometry import Point, box

from src.visualize import build_decision_map


def test_existing_hub_popup_uses_name_and_facility_type_safely(tmp_path):
    scored_sites = gpd.GeoDataFrame(
        {
            "h3_id": ["candidate-1"],
            "suitability_score": [0.8],
            "expansion_candidate": [False],
            "dist_to_existing_m": [500.0],
            "competitors_catchment_count": [1],
            "finance_anchors_catchment_count": [2],
            "retail_anchors_catchment_count": [3],
            "transit_catchment_count": [4],
        },
        geometry=[box(680000, 9850000, 680100, 9850100)],
        crs="EPSG:32737",
    )
    existing_hubs = gpd.GeoDataFrame(
        {
            "name": ["Clinic <Westlands> & Care"],
            "amenity": ["clinic"],
        },
        geometry=[Point(680050, 9850050)],
        crs="EPSG:32737",
    )
    output_html = tmp_path / "decision-map.html"

    build_decision_map(scored_sites, existing_hubs, output_html, top_n=0)

    html = output_html.read_text(encoding="utf-8")
    assert "Clinic &lt;Westlands&gt; &amp; Care" in html
    assert "Type: Clinic" in html
    assert "Clinic &lt;Westlands&gt; &amp; Care (Clinic)" in html
