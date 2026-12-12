import geopandas as gpd
import networkx as nx
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from src.features import compute_network_isochrones, engineer_spatial_features


def test_compute_network_isochrones_with_synthetic_graph():
    crs = "EPSG:32737"
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = crs
    node_coordinates = {
        0: (500000, 9850000),
        1: (500100, 9850000),
        2: (500000, 9850100),
        3: (500100, 9850100),
    }
    for node, (x, y) in node_coordinates.items():
        graph.add_node(node, x=x, y=y)
    for source in node_coordinates:
        for target in node_coordinates:
            if source != target:
                graph.add_edge(source, target, length=100)

    grid = gpd.GeoDataFrame(
        {"h3_id": ["cell-1", "cell-2"]},
        geometry=[
            box(499990, 9849990, 500010, 9850010),
            box(500090, 9850090, 500110, 9850110),
        ],
        crs=crs,
    )

    isochrones = compute_network_isochrones(grid, graph)

    assert isochrones["h3_id"].tolist() == ["cell-1", "cell-2"]
    assert isochrones.crs.to_epsg() == 32737
    assert isochrones.geometry.is_valid.all()
    assert (isochrones.geometry.area > 0).all()


def test_optional_population_zonal_statistics(tmp_path):
    crs = "EPSG:32737"
    raster_path = tmp_path / "population.tif"
    population_values = np.arange(1, 17, dtype=np.int16).reshape((4, 4))
    population_values[1, 1] = -9999

    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype=population_values.dtype,
        crs=crs,
        transform=from_origin(0, 40, 10, 10),
        nodata=-9999,
    ) as population_raster:
        population_raster.write(population_values, 1)

    catchment = box(0, 20, 20, 40)
    outside_raster = box(100, 100, 110, 110)
    grid = gpd.GeoDataFrame(
        {"h3_id": ["cell-1", "cell-2"]},
        geometry=[catchment, outside_raster],
        crs=crs,
    )
    isochrones = gpd.GeoDataFrame(
        {"h3_id": ["cell-1", "cell-2"]},
        geometry=[catchment, outside_raster],
        crs=crs,
    )
    poi = gpd.GeoDataFrame(geometry=[Point(5, 35)], crs=crs)
    existing_hubs = gpd.GeoDataFrame(geometry=[Point(5, 35)], crs=crs)

    features_without_raster = engineer_spatial_features(
        grid, isochrones, {"shops": poi}, existing_hubs
    )
    assert "catchment_population" not in features_without_raster.columns
    assert (
        features_without_raster.set_index("h3_id").loc[
            "cell-1", "shops_catchment_count"
        ]
        == 1
    )

    features_with_raster = engineer_spatial_features(
        grid,
        isochrones,
        {"shops": poi},
        existing_hubs,
        pop_raster_path=raster_path,
    )

    features_by_id = features_with_raster.set_index("h3_id")
    assert features_by_id.loc["cell-1", "catchment_population"] == 8.0
    assert features_by_id.loc["cell-2", "catchment_population"] == 0.0
    assert features_by_id.loc["cell-1", "shops_catchment_count"] == 1
