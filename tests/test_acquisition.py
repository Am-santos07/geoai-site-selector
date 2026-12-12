import geopandas as gpd
from shapely.geometry import box

from src.acquisition import build_h3_grid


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
