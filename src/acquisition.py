# src/acquisition.py
from pathlib import Path
import geopandas as gpd
import h3
import osmnx as ox
from shapely.geometry import Point, Polygon, mapping

# Configure OSMnx caching & polite Overpass timeout so repeated runs are instant
ox.settings.use_cache = True
ox.settings.cache_folder = "./data/raw/osm_cache"
ox.settings.requests_timeout = 180


def build_study_area_from_point(
    lat: float, lon: float, radius_m: float, target_crs: str
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Create a circular study boundary in metric CRS and WGS84 around a center coordinate."""
    pt_wgs84 = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326")
    pt_proj = pt_wgs84.to_crs(target_crs)
    boundary_proj = gpd.GeoDataFrame(
        {"name": ["Study Area"], "geometry": pt_proj.buffer(radius_m)}, crs=target_crs
    )
    boundary_wgs84 = boundary_proj.to_crs("EPSG:4326")
    return boundary_wgs84, boundary_proj


# AI-assisted: version-compatible H3 hexagonal grid generator supporting both h3 v3 and v4 APIs
def build_h3_grid(boundary_wgs84: gpd.GeoDataFrame, resolution: int, target_crs: str) -> gpd.GeoDataFrame:
    """Generate an H3 hexagonal grid covering the study boundary and project to metric CRS."""
    geom = boundary_wgs84.geometry.union_all()
    geojson_geom = mapping(geom)

    if hasattr(h3, "geo_to_cells"):
        hex_ids = list(h3.geo_to_cells(geojson_geom, resolution))
        polygons = [
            Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)])
            for cell in hex_ids
        ]
    else:
        hex_ids = list(h3.polyfill_geojson(geojson_geom, resolution))
        polygons = [
            Polygon(h3.h3_to_geo_boundary(cell, geo_json=True))
            for cell in hex_ids
        ]

    grid_wgs84 = gpd.GeoDataFrame({"h3_id": hex_ids, "geometry": polygons}, crs="EPSG:4326")
    grid_proj = grid_wgs84.to_crs(target_crs)
    grid_proj["centroid"] = grid_proj.geometry.centroid
    return grid_proj


def fetch_osm_layers_by_polygon(
    boundary_wgs84: gpd.GeoDataFrame,
    target_crs: str,
    tag_groups: dict[str, dict],
    network_type: str = "walk",
) -> tuple[object, dict[str, gpd.GeoDataFrame]]:
    """Download OSM street network and categorized POI layers inside boundary_wgs84."""
    poly_wgs84 = boundary_wgs84.geometry.union_all()
    graph = ox.graph_from_polygon(poly_wgs84, network_type=network_type, simplify=True)
    graph_proj = ox.project_graph(graph, to_crs=target_crs)

    layers = {}
    for layer_name, tags in tag_groups.items():
        try:
            gdf = ox.features_from_polygon(poly_wgs84, tags=tags)
            gdf_proj = gdf.to_crs(target_crs).copy()
            gdf_proj["geometry"] = gdf_proj.geometry.representative_point()
            columns = ["geometry"]
            if layer_name == "existing_hubs":
                columns.extend(
                    column
                    for column in ("name", "amenity")
                    if column in gdf_proj.columns
                )
            layers[layer_name] = gdf_proj[columns].reset_index(drop=True)
        except Exception:
            layers[layer_name] = gpd.GeoDataFrame(geometry=[], crs=target_crs)

    return graph_proj, layers


def save_to_gpkg(layers: dict[str, gpd.GeoDataFrame], output_path: Path) -> None:
    """Save multiple GeoDataFrames into a single GeoPackage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for layer_name, gdf in layers.items():
        if len(gdf) == 0:
            continue
        clean_gdf = gdf.drop(columns=["centroid"], errors="ignore")
        clean_gdf.to_file(output_path, layer=layer_name, driver="GPKG")