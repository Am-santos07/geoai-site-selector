import geopandas as gpd
from shapely.geometry import Point, box

from src import acquisition
from src.acquisition import build_h3_grid, fetch_osm_layers_by_polygon


def test_build_h3_grid_projects_valid_polygons():
    boundary_wgs84 = gpd.GeoDataFrame(
        geometry=[box(36.80, -1.30, 36.82, -1.28)],
        crs="EPSG:4326",
    )

    grid = build_h3_grid(
        boundary_wgs84,
        resolution=8,
        target_crs="EPSG:32737",
    )

    assert not grid.empty
    assert grid.crs.to_epsg() == 32737
    assert grid.geometry.geom_type.eq("Polygon").all()
    assert grid.geometry.is_valid.all()
    assert (grid.geometry.area > 0).all()
    assert grid["centroid"].geom_type.eq("Point").all()


def test_fetch_osm_layers_preserves_existing_hub_labels(monkeypatch):
    boundary = gpd.GeoDataFrame(
        geometry=[box(36.80, -1.30, 36.82, -1.28)],
        crs="EPSG:4326",
    )
    source_hubs = gpd.GeoDataFrame(
        {
            "name": ["Nairobi Clinic"],
            "amenity": ["clinic"],
        },
        geometry=[Point(36.81, -1.29)],
        crs="EPSG:4326",
    )
    source_retail = gpd.GeoDataFrame(
        geometry=[Point(36.81, -1.29)],
        crs="EPSG:4326",
    )
    graph = object()
    monkeypatch.setattr(acquisition.ox, "graph_from_polygon", lambda *args, **kwargs: graph)
    monkeypatch.setattr(acquisition.ox, "project_graph", lambda graph, to_crs: graph)
    monkeypatch.setattr(
        acquisition.ox,
        "features_from_polygon",
        lambda polygon, tags: (
            source_hubs if tags == {"amenity": "clinic"} else source_retail
        ),
    )

    _, layers = fetch_osm_layers_by_polygon(
        boundary,
        target_crs="EPSG:32737",
        tag_groups={
            "existing_hubs": {"amenity": "clinic"},
            "retail": {"shop": "supermarket"},
        },
    )

    assert layers["existing_hubs"].crs.to_epsg() == 32737
    assert layers["existing_hubs"].loc[0, "name"] == "Nairobi Clinic"
    assert layers["existing_hubs"].loc[0, "amenity"] == "clinic"
    assert list(layers["retail"].columns) == ["geometry"]
