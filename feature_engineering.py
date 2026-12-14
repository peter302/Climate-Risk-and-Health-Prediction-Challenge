"""Build model features. Constants come from the training rows and are reused for every other frame."""
import numpy as np
import pandas as pd

from config import (
    FEATURE_COLUMNS, HEAT_THRESHOLD, FROST_THRESHOLD, HEAVY_RAIN_MM, N_LAT_LON_BINS,
)

SEASON_MAP = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


def _add_dates_and_temps(df):
    out = df.copy()
    out["deathdate"] = pd.to_datetime(out["deathdate"], errors="coerce")
    out["day_of_year"] = out["deathdate"].dt.dayofyear
    out["month"] = out["deathdate"].dt.month
    out["year"] = out["deathdate"].dt.year
    out["day_of_week"] = out["deathdate"].dt.dayofweek
    out["temperature_range"] = out["max_temperature"] - out["min_temperature"]
    out["mean_temperature"] = (out["max_temperature"] + out["min_temperature"]) / 2
    return out


def _bin_index(values, edges):
    """Bin index for each value, using edges from the training data. Values outside that range go to the first or last bin."""
    return np.digitize(np.asarray(values), np.asarray(edges[1:-1]))


def fit_feature_state(train):
    """Learn the constants that transform needs from the training rows."""
    base = _add_dates_and_temps(train)
    return {
        "zone_categories": sorted(base["zone"].dropna().unique().tolist()),
        "gender_categories": sorted(base["gender"].dropna().unique().tolist()),
        "lat_edges": np.linspace(base["latitude"].min(), base["latitude"].max(),
                                 N_LAT_LON_BINS + 1).tolist(),
        "lon_edges": np.linspace(base["longitude"].min(), base["longitude"].max(),
                                 N_LAT_LON_BINS + 1).tolist(),
        "temp_range_q75": float(base["temperature_range"].quantile(0.75)),
        "ndvi_q25": float(base["ndvi_30d"].quantile(0.25)),
        "slope_q75": float(base["slope"].quantile(0.75)),
        "zone_mean_temp": {k: float(v) for k, v in
                           base.groupby("zone")["mean_temperature"].mean().items()},
        "zone_mean_precip": {k: float(v) for k, v in
                             base.groupby("zone")["precipitation"].mean().items()},
        "global_mean_temp": float(base["mean_temperature"].mean()),
        "global_mean_precip": float(base["precipitation"].mean()),
    }


def transform(df, state):
    """Build the model features for any frame from the stored constants."""
    out = _add_dates_and_temps(df)

    out["season"] = out["month"].map(SEASON_MAP)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["day_of_yr_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365)
    out["day_of_yr_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365)

    out["is_extreme_heat"] = (out["max_temperature"] > HEAT_THRESHOLD).astype(int)
    out["is_frost_day"] = (out["min_temperature"] < FROST_THRESHOLD).astype(int)
    out["is_high_temp_range"] = (out["temperature_range"] > state["temp_range_q75"]).astype(int)

    out["is_rainy_day"] = (out["precipitation"] > 0).astype(int)
    out["is_heavy_rain"] = (out["precipitation"] > HEAVY_RAIN_MM).astype(int)
    out["log_precip"] = np.log1p(out["precipitation"])
    out["hot_rainy"] = out["is_extreme_heat"] * out["is_rainy_day"]
    out["temp_season"] = out["mean_temperature"] * out["season"]

    out["temp_anomaly_30d"] = out["mean_temperature"] - out["tavg_30d"]
    out["log_rain_30d"] = np.log1p(out["rain_sum_30d"])
    out["precip_vs_30d"] = out["precipitation"] - out["rain_sum_30d"] / 30

    out["low_ndvi"] = (out["ndvi_30d"] < state["ndvi_q25"]).astype(int)
    out["hot_dry"] = out["is_extreme_heat"] * out["low_ndvi"]

    out["log_elevation"] = np.log1p(out["elevation"].clip(lower=0))
    out["high_slope"] = (out["slope"] > state["slope_q75"]).astype(int)

    out["lat_bin"] = _bin_index(out["latitude"], state["lat_edges"])
    out["lon_bin"] = _bin_index(out["longitude"], state["lon_edges"])
    out["lat_lon_product"] = out["latitude"] * out["longitude"]

    out["is_elderly"] = (out["age"] >= 65).astype(int)
    out["is_young"] = (out["age"] <= 5).astype(int)
    out["elderly_heat"] = out["is_elderly"] * out["is_extreme_heat"]

    zone_temp = out["zone"].map(state["zone_mean_temp"]).fillna(state["global_mean_temp"])
    out["temp_vs_zone"] = out["mean_temperature"] - zone_temp
    out["precip_zone_mean"] = (out["zone"].map(state["zone_mean_precip"])
                               .fillna(state["global_mean_precip"]))

    out["zone"] = pd.Categorical(out["zone"], categories=state["zone_categories"])
    out["gender"] = pd.Categorical(out["gender"], categories=state["gender_categories"])
    out["season"] = pd.Categorical(out["season"], categories=[0, 1, 2, 3])

    return out[FEATURE_COLUMNS]
