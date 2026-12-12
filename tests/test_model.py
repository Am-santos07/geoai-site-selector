import geopandas as gpd
import pytest
from shapely.geometry import Point

from src.model import score_candidate_sites


@pytest.fixture(scope="module")
def scored_sites():
    rows = []
    negative_distances = [799.0, 800.0, 801.0, 1200.0]
    for cluster in range(3):
        x_offset = 500000 + cluster * 10000
        y_offset = 9850000 + cluster * 10000
        for offset in range(8):
            is_hub = offset < 4
            rows.append(
                {
                    "h3_id": f"cell-{cluster}-{offset}",
                    "geometry": Point(x_offset + offset * 10, y_offset + offset * 10),
                    "has_existing_hub": int(is_hub),
                    "dist_to_existing_m": (
                        0.0 if is_hub else negative_distances[offset - 4]
                    ),
                    "poi_count": float(offset + cluster),
                }
            )

    features = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32737")
    return score_candidate_sites(
        features,
        feature_cols=["poi_count"],
        n_spatial_folds=3,
        random_state=7,
    )[0]


def test_suitability_scores_are_finite_probabilities(scored_sites):
    scores = scored_sites["suitability_score"]

    assert scores.notna().all()
    assert scores.between(0.0, 1.0, inclusive="both").all()


def test_expansion_candidates_respect_whitespace_threshold(scored_sites):
    candidates = scored_sites.set_index("h3_id")["expansion_candidate"]

    for cluster in range(3):
        assert not candidates[f"cell-{cluster}-4"]
        assert candidates[f"cell-{cluster}-5"]
        assert candidates[f"cell-{cluster}-6"]
        assert candidates[f"cell-{cluster}-7"]

    assert not scored_sites.loc[
        scored_sites["has_existing_hub"] == 1, "expansion_candidate"
    ].any()
