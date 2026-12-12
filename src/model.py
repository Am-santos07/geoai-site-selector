# src/model.py
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


# AI-assisted: spatially blocked cross-validation and Random Forest site suitability scorer
def score_candidate_sites(
    features_gdf: gpd.GeoDataFrame,
    feature_cols: list[str],
    min_whitespace_dist_m: float = 800.0,
    n_spatial_folds: int = 5,
    random_state: int = 42,
) -> tuple[gpd.GeoDataFrame, pd.Series, float]:
    """Train a spatially cross-validated Random Forest and predict suitability scores."""
    df = features_gdf.copy()
    model_feature_cols = list(feature_cols)
    if (
        "catchment_population" in df.columns
        and "catchment_population" not in model_feature_cols
    ):
        model_feature_cols.append("catchment_population")

    # Create geographic blocks for spatial cross-validation
    coords = np.column_stack([df.geometry.centroid.x, df.geometry.centroid.y])
    df["spatial_fold"] = KMeans(n_clusters=n_spatial_folds, random_state=random_state, n_init=10).fit_predict(coords)

    # Positive samples = existing hubs; Negative samples = cells well outside existing catchments
    positives = df[df["has_existing_hub"] == 1]
    negatives = df[(df["has_existing_hub"] == 0) & (df["dist_to_existing_m"] >= min_whitespace_dist_m)]

    n_neg = min(len(negatives), len(positives) * 3)
    train_df = pd.concat([positives, negatives.sample(n=n_neg, random_state=random_state)], ignore_index=True)

    X = train_df[model_feature_cols]
    y = train_df["has_existing_hub"]
    groups = train_df["spatial_fold"]

    gkf = GroupKFold(n_splits=min(n_spatial_folds, groups.nunique()))
    oof_preds = np.zeros(len(train_df))

    for train_idx, val_idx in gkf.split(X, y, groups):
        clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=random_state)
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[val_idx] = clf.predict_proba(X.iloc[val_idx])[:, 1]

    cv_auc = roc_auc_score(y, oof_preds)

    # Fit final model on all labeled samples and score every grid cell
    final_model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=random_state)
    final_model.fit(X, y)

    df["suitability_score"] = final_model.predict_proba(df[model_feature_cols])[:, 1]
    # Flag top-scoring expansion candidates that do not cannibalize existing locations
    df["expansion_candidate"] = (df["has_existing_hub"] == 0) & (df["dist_to_existing_m"] >= min_whitespace_dist_m)

    importances = pd.Series(final_model.feature_importances_, index=model_feature_cols).sort_values(ascending=True)
    return df, importances, cv_auc