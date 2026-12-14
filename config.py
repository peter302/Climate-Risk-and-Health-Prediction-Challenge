"""Settings shared by training, experiments and the API."""
import numpy as np

SEED = 42
N_SPLITS = 5                       # GroupKFold folds, grouped by location
MAX_TREES = 600                    # largest tree count to try
LEARNING_RATE = 0.03
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
THRESHOLD_SMOOTH_STEPS = 5         # width of the smoothing window over thresholds

TARGET = "is_climate_sensitive"
ID_COL = "ID"
GROUP_COL = "location"

HEAT_THRESHOLD = 35                # deg C, daily maximum
FROST_THRESHOLD = 0                # deg C, daily minimum
HEAVY_RAIN_MM = 20
N_LAT_LON_BINS = 20

CATEGORICAL_COLUMNS = ["zone", "gender", "season"]

RAW_NUMERIC_COLUMNS = [
    "age", "avg_temperature", "max_temperature", "min_temperature", "precipitation",
    "elevation", "hot_days_30d", "max_daily_rain_30d", "ndvi_30d", "ndvi_90d",
    "rain_days_30d", "rain_sum_30d", "rain_sum_7d", "rain_sum_90d", "slope",
    "tavg_30d", "tavg_7d", "tavg_90d", "temp_range_mean_30d", "tmax_30d", "tmin_30d",
]

ENGINEERED_COLUMNS = [
    "year", "month", "day_of_year", "day_of_week", "month_sin", "month_cos",
    "day_of_yr_sin", "day_of_yr_cos", "temperature_range", "mean_temperature",
    "is_extreme_heat", "is_frost_day", "is_high_temp_range",
    "is_rainy_day", "is_heavy_rain", "log_precip", "hot_rainy", "temp_season",
    "temp_anomaly_30d", "log_rain_30d", "precip_vs_30d",
    "low_ndvi", "hot_dry", "log_elevation", "high_slope",
    "lat_bin", "lon_bin", "lat_lon_product",
    "is_elderly", "is_young", "elderly_heat", "temp_vs_zone", "precip_zone_mean",
]

FEATURE_COLUMNS = RAW_NUMERIC_COLUMNS + ENGINEERED_COLUMNS + CATEGORICAL_COLUMNS

# Empty: keeping every feature scored better in experiment.py.
EXCLUDE_FEATURES = []
