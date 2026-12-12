# src/features.py
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
from shapely.geometry import MultiPoint


# AI-assisted: street-network isochrone builder using NetworkX ego_graph
def compute_network_isochrones(
    grid_proj: gpd.GeoDataFrame,
    graph_proj: nx.MultiDiGraph,
    trip_time_min: float = 10.0,
    travel_speed_kmh: float = 4.5,
) -> gpd.GeoDataFrame:
    """Build street-network walking/driving catchment polygons for each H3 cell."""
    meters_per_min = (travel_speed_kmh * 1000.0) / 60.0
    max_dist_m = trip_time_min * meters_per_min

    centroids = grid_proj.geometry.centroid
    nearest_nodes = ox.distance.nearest_nodes(graph_proj, X=centroids.x, Y=centroids.y)

    node_coords = {
        node: (data["x"], data["y"]) for node, data in graph_proj.nodes(data=True)
    }

    isochrone_polys = []
    for node in nearest_nodes:
        subgraph = nx.ego_graph(graph_proj, node, radius=max_dist_m, distance="length")
        pts = [node_coords[n] for n in subgraph.nodes if n in node_coords]
        if len(pts) >= 3:
            poly = MultiPoint(pts).convex_hull.buffer(75)
        else:
            poly = MultiPoint(pts).buffer(150)
        isochrone_polys.append(poly)

    iso_gdf = grid_proj[["h3_id"]].copy()
    iso_gdf["geometry"] = isochrone_polys
    return gpd.GeoDataFrame(iso_gdf, geometry="geometry", crs=grid_proj.crs)


def engineer_spatial_features(
    grid_proj: gpd.GeoDataFrame,
    isochrones: gpd.GeoDataFrame,
    poi_layers: dict[str, gpd.GeoDataFrame],
    existing_hubs: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Enrich H3 cells with catchment POI counts and distance to nearest existing hub."""
    features_df = grid_proj[["h3_id", "geometry"]].copy()

    # Count POIs within each cell's street-network catchment
    for name, poi_gdf in poi_layers.items():
        joined = gpd.sjoin(isochrones[["h3_id", "geometry"]], poi_gdf, how="left", predicate="intersects")
        counts = joined.groupby("h3_id")["index_right"].count().rename(f"{name}_catchment_count")
        features_df = features_df.merge(counts, on="h3_id", how="left")
        features_df[f"{name}_catchment_count"] = features_df[f"{name}_catchment_count"].fillna(0)

    # Distance from each cell centroid to nearest existing target location (cannibalization metric)
    centroids_gdf = gpd.GeoDataFrame(
        features_df[["h3_id"]], geometry=features_df.geometry.centroid, crs=features_df.crs
    )
    nearest = gpd.sjoin_nearest(
        centroids_gdf, existing_hubs[["geometry"]], how="left", distance_col="dist_to_existing_m"
    )
    nearest = nearest.groupby("h3_id")["dist_to_existing_m"].min().reset_index()
    features_df = features_df.merge(nearest, on="h3_id", how="left")

    # Label cells containing an existing hub as positive class (1)
    hub_join = gpd.sjoin(features_df[["h3_id", "geometry"]], existing_hubs, how="inner", predicate="intersects")
    positive_ids = set(hub_join["h3_id"].unique())
    features_df["has_existing_hub"] = np.where(features_df["h3_id"].isin(positive_ids), 1, 0)

    return features_df