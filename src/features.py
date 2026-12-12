# src/features.py
from pathlib import Path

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
    pop_raster_path: Path | None = None,
) -> gpd.GeoDataFrame:
    """Enrich cells with POI counts and optional band-1 population totals by pixel center."""
    if grid_proj.crs is None:
        raise ValueError("grid_proj must have a defined CRS.")

    grid_crs = grid_proj.crs
    axis_info = grid_crs.axis_info
    if (
        not grid_crs.is_projected
        or not axis_info
        or any(axis.unit_conversion_factor != 1.0 for axis in axis_info)
    ):
        raise ValueError("grid_proj must use a projected CRS with meter units.")

    spatial_layers = [
        ("isochrones", isochrones),
        ("existing_hubs", existing_hubs),
    ]
    spatial_layers.extend(
        (f"POI layer {name!r}", poi_gdf) for name, poi_gdf in poi_layers.items()
    )
    for layer_name, layer in spatial_layers:
        if layer.crs is None:
            raise ValueError(f"{layer_name} must have a defined CRS.")
        if layer.crs != grid_crs:
            raise ValueError(
                f"{layer_name} CRS ({layer.crs}) does not match "
                f"grid_proj CRS ({grid_crs})."
            )

    features_df = grid_proj[["h3_id", "geometry"]].copy()

    # Count POIs within each cell's street-network catchment
    for name, poi_gdf in poi_layers.items():
        joined = gpd.sjoin(isochrones[["h3_id", "geometry"]], poi_gdf, how="left", predicate="intersects")
        counts = joined.groupby("h3_id")["index_right"].count().rename(f"{name}_catchment_count")
        features_df = features_df.merge(counts, on="h3_id", how="left")
        features_df[f"{name}_catchment_count"] = features_df[f"{name}_catchment_count"].fillna(0)

    if pop_raster_path is not None:
        import rasterio
        from rasterio.errors import WindowError
        from rasterio.features import geometry_mask, geometry_window
        from shapely.geometry import mapping

        with rasterio.open(pop_raster_path) as population_raster:
            if population_raster.crs is None:
                raise ValueError("Population raster must have a defined CRS.")

            raster_isochrones = isochrones.to_crs(population_raster.crs)
            population_totals = []
            for geometry in raster_isochrones.geometry:
                if geometry is None or geometry.is_empty:
                    population_totals.append(0.0)
                    continue

                raster_geometry = mapping(geometry)
                try:
                    window = geometry_window(population_raster, [raster_geometry])
                except WindowError:
                    population_totals.append(0.0)
                    continue

                values = population_raster.read(1, window=window, masked=True)
                within_isochrone = geometry_mask(
                    [raster_geometry],
                    out_shape=values.shape,
                    transform=population_raster.window_transform(window),
                    all_touched=False,
                    invert=True,
                )
                values = np.ma.masked_array(
                    values,
                    mask=np.ma.getmaskarray(values) | ~within_isochrone,
                )
                values = np.ma.masked_invalid(values)
                population_totals.append(float(values.sum(dtype=np.float64)))

        population_features = isochrones[["h3_id"]].copy()
        population_features["catchment_population"] = population_totals
        features_df = features_df.merge(population_features, on="h3_id", how="left")
        features_df["catchment_population"] = features_df["catchment_population"].fillna(0.0)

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