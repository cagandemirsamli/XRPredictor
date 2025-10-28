# ===== 0. CONFIG & IMPORTS =====
import pandas as pd
import zipfile
import os
import requests
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# ===== 1. INGESTION =====
def unzip_data(start, end):
    # create month range
    months = pd.date_range(start=start, end=end, freq="MS")
    month_list = months.strftime("%Y-%m").to_list()

    # define where zips and extracted files will go
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    zip_dir = os.path.join(project_root, "data", "raw", "binance_zip")
    monthly_dir = os.path.join(project_root, "data", "raw", "binance_monthly")
    os.makedirs(zip_dir, exist_ok=True)
    os.makedirs(monthly_dir, exist_ok=True)

    base_url = "https://data.binance.vision/data/spot/monthly/klines/XRPUSDT/1h/"

    for date in month_list:
        filename = f"XRPUSDT-1h-{date}.zip"
        url = base_url + filename
        zip_path = os.path.join(zip_dir, filename)

        # check if already extracted csv file exists
        csv_filename = filename.replace(".zip", ".csv")
        csv_path = os.path.join(monthly_dir, csv_filename)
        if os.path.exists(csv_path):
            print(f"[SKIP] {csv_filename} already exists.")
            continue

        # download the zip
        print(f"[DOWNLOADING] {filename} ...")
        r = requests.get(url, stream=True)
        if r.status_code != 200:
            print(f"[MISS] {filename} not found on server.")
            continue

        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

        # extract into binance_monthly
        try:
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(monthly_dir)
            print(f"[OK] Extracted {csv_filename}")
        except zipfile.BadZipFile:
            print(f"[ERROR] Corrupt zip: {filename}, removing file.")
            os.remove(zip_path)
            continue


def gather_data(absolute_path):
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "how_much_XRP_bought", "how_much_USDT_spent", "ignore"
    ]
    all_data = pd.DataFrame({})
    for filename in os.listdir(absolute_path):
        full_path = os.path.join(absolute_path, filename)
        df = pd.read_csv(full_path, names=cols, header=None)
        all_data = pd.concat([all_data, df], ignore_index=True)

    # 1) ensure numeric
    all_data["open_time"] = pd.to_numeric(all_data["open_time"], errors="coerce")
    all_data["close_time"] = pd.to_numeric(all_data["close_time"], errors="coerce")

    # 2) detect µs and convert to ms (>= 1e14 ≈ microseconds for these ranges)
    us_mask_ot = all_data["open_time"] >= 10 ** 14
    us_mask_ct = all_data["close_time"] >= 10 ** 14
    all_data.loc[us_mask_ot, "open_time"] = (all_data.loc[us_mask_ot, "open_time"] // 1000)
    all_data.loc[us_mask_ct, "close_time"] = (all_data.loc[us_mask_ct, "close_time"] // 1000)

    # 3) now convert (everything is ms)
    all_data["open_time"] = pd.to_datetime(all_data["open_time"], unit="ms", utc=True)
    all_data["close_time"] = pd.to_datetime(all_data["close_time"], unit="ms", utc=True)
    all_data = all_data.drop(columns=["ignore"])
    all_data = all_data.sort_values("open_time", ascending=True).reset_index(drop=True)

    all_data["skip"] = 0

    # there are 4 rows with existing timestamps but no trades
    #all_data = all_data.copy()
    #all_data.loc[all_data["volume"] == 0, "skip"] = 1

    return all_data

def interpolation(dataframe):

    # Turn the "open_time" Series into datetime objects if they aren't already
    dataframe = dataframe.copy()
    dataframe["open_time"] = pd.to_datetime(dataframe["open_time"], utc=True)

    # Create the full proper range
    start = dataframe["open_time"].iloc[0]
    end = dataframe["open_time"].iloc[-1]
    range = pd.date_range(start=start, end=end, freq="h")

    # Set index to be the "open_time" feature
    dataframe = dataframe.set_index("open_time")
    # Reindex the dataframe so that the missing lines are also included as indexes to prepare data for interpolation
    dataframe = dataframe.reindex(range)
    # Now that we have the missing rows, we can change indexes back to original forms
    dataframe = dataframe.reset_index().rename(columns={"index": "open_time"})

    # Mark rows that were created by reindex
    interpolation_rows = dataframe.isna().any(axis=1)

    # Interpolate only numeric columns
    numeric_cols = dataframe.select_dtypes(include=[np.number]).columns
    dataframe[numeric_cols] = dataframe[numeric_cols].interpolate(method="linear")

    # Assign the close_time column to be the non-missing open_time column + 1 hour
    dataframe["close_time"] = dataframe["open_time"] + pd.Timedelta(hours=1)

    # Create the skip column for the interpolated rows or rows with 0 volume so that they are ignored during training
    dataframe["skip"] = (interpolation_rows | (dataframe.get("volume", 0) == 0)).astype("int8")
    return dataframe

# ===== 2. FEATURE ENGINEERING =====
def feature_engineering(dataframe):

    # dive deeper into open_time and tear it apart
    # make sure open_time is datetime
    dataframe["open_time"] = pd.to_datetime(dataframe["open_time"], utc=True)

    # extract hour and day of week
    dataframe["hour"] = dataframe["open_time"].dt.hour
    dataframe["dow"] = dataframe["open_time"].dt.dayofweek  # Monday=0, Sunday=6

    # cyclical encodings
    dataframe["hour_sin"] = np.sin(2 * np.pi * dataframe["hour"] / 24)
    dataframe["hour_cos"] = np.cos(2 * np.pi * dataframe["hour"] / 24)

    dataframe["dow_sin"] = np.sin(2 * np.pi * dataframe["dow"] / 7)
    dataframe["dow_cos"] = np.cos(2 * np.pi * dataframe["dow"] / 7)

    # drop raw time cols
    dataframe = dataframe.drop(columns=["hour", "dow"])

    # calculate returns
    dataframe["simple_return"] = (dataframe["close"].shift(-1) / dataframe["close"]) - 1
    # don' need it for now, maybe later on
    # dataframe["log_return"] = np.log(dataframe["close"] / dataframe["close"].shift(1))

    # calculate volatilities
    dataframe["volatility_1d"] = dataframe["simple_return"].rolling(window=24).std()
    dataframe["volatility_1w"] = dataframe["simple_return"].rolling(window=168).std()

    # calculate EMA's (exponential moving averages)
    dataframe["ema_12"] = dataframe["close"].ewm(span=12, adjust=False).mean()
    dataframe["ema_24"] = dataframe["close"].ewm(span=24, adjust=False).mean()
    dataframe["ema_ratio"] = dataframe["ema_12"] / dataframe["ema_24"]

    # calculate ATR (average true range)
    tr1 = dataframe["high"] - dataframe["low"]
    tr2 = (dataframe["high"] - dataframe["close"].shift(1)).abs()
    tr3 = (dataframe["low"] - dataframe["close"].shift(1)).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    dataframe["atr"] = true_range.rolling(window=14).mean()

    # calculate RSI (relative strength index)
    delta = dataframe["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    dataframe["rsi"] = 100 - (100 / (1 + rs))

    # calculate range, body, upper wick and lower wick
    dataframe["range"] = dataframe["high"] - dataframe["low"]
    dataframe["body"] = (dataframe["close"] - dataframe["open"]).abs()
    dataframe["upper_wick"] = dataframe["high"] - dataframe[["open", "close"]].max(axis=1)
    dataframe["lower_wick"] = dataframe[["open", "close"]].min(axis=1) - dataframe["low"]

    # calculate volume z-score
    rolling_mean = dataframe["volume"].rolling(window=24).mean()
    rolling_std = dataframe["volume"].rolling(window=24).std()
    dataframe["volume_z-score"] = (dataframe["volume"] - rolling_mean) / rolling_std

    # data clean-up
    max_nan_rows = dataframe.isna().sum().max()
    dataframe = dataframe.iloc[max_nan_rows:]
    dataframe = dataframe.reset_index(drop=True)

    # simple_return is the new label, we should drop it from the features column after volatilities are calculated
    dataframe = dataframe.drop(columns="simple_return")

    # we can also drop the close_time since it doesn't contribute mathematically to model performance
    dataframe = dataframe.drop(columns="close_time")

    return dataframe

# ===== 3. LABELING =====
def create_labels(dataframe):

    dataframe["return (label)"] = (dataframe["close"].shift(-1) / dataframe["close"]) - 1
    dataframe = dataframe.iloc[:-1]
    return dataframe

# ===== 4. SPLITS + EMBARGO =====
def create_splits(dataframe, tcol="timestamp", ycol="return (label)", embargo_hours=168):

    # Ensure UTC timestamps & sort
    dataframe = dataframe.copy()
    dataframe[tcol] = pd.to_datetime(dataframe[tcol], utc=True)
    dataframe = dataframe.sort_values(tcol).reset_index(drop=True)

    # Nominal calendar boundaries (UTC)
    t_train_end = pd.Timestamp("2022-12-31 23:00", tz="UTC")
    t_val_start = pd.Timestamp("2023-01-01 00:00", tz="UTC")
    t_val_end = pd.Timestamp("2024-03-31 23:00", tz="UTC")
    t_test_start = pd.Timestamp("2024-04-01 00:00", tz="UTC")
    t_test_end = pd.Timestamp("2025-07-31 23:00", tz="UTC")

    emb = pd.Timedelta(hours=embargo_hours)

    # Effective windows with 7d embargo
    train_start_eff = dataframe[tcol].iloc[0]
    train_end_eff = min(t_train_end, t_val_start - emb)
    val_start_eff = max(t_val_start + emb, train_end_eff + emb)
    val_end_eff = min(t_val_end,   t_test_start - emb)
    test_start_eff = max(t_test_start + emb, val_end_eff + emb)
    test_end_eff = t_test_end

    # Convert times → row indices (searchsorted on int64 for speed/robustness)
    ts_i64 = dataframe[tcol].astype("int64")
    def left(t): return ts_i64.searchsorted(pd.Timestamp(t).value, side="left")
    def right(t): return ts_i64.searchsorted(pd.Timestamp(t).value, side="right") - 1

    i_tr0, i_tr1 = left(train_start_eff), right(train_end_eff)
    i_va0, i_va1 = left(val_start_eff),   right(val_end_eff)
    i_te0, i_te1 = left(test_start_eff),  right(test_end_eff)

    # Slice (use iloc; end is inclusive)
    train = dataframe.iloc[i_tr0:i_tr1+1].copy()
    val = dataframe.iloc[i_va0:i_va1+1].copy()
    test = dataframe.iloc[i_te0:i_te1+1].copy()

    # Drop last row of each split if label needs t+1
    if ycol in dataframe.columns:
        if len(train) > 0: train = train.iloc[:-1]
        if len(val) > 0: val = val.iloc[:-1]
        if len(test) > 0: test = test.iloc[:-1]

    return dataframe, train, val, test

# ===== 5. PREPROCESSING =====

def preprocessing(train, val, test):

    # Split the dataframe columns into categories
    no_preprocessing_needed = ["open_time", "skip", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "ema_ratio", "rsi", "volume_z-score", "return (label)"]
    price_level = ["open", "high", "low", "close", "ema_12", "ema_24"]
    heavy_tailed = ["volume", "quote_asset_volume", "number_of_trades", "how_much_XRP_bought", "how_much_USDT_spent"]
    volatility_range_geometry = ["volatility_1d", "volatility_1w", "atr", "range", "body", "upper_wick", "lower_wick"]

    # Create copies of original splits
    train = train.copy()
    val = val.copy()
    test = test.copy()

    # Apply log1p to bound heavy tailed attributes
    for feature in heavy_tailed:
        train[feature] = np.log1p(train[feature])
        val[feature] = np.log1p(val[feature])
        test[feature] = np.log1p(test[feature])

    # Apply StandardScaler to preprocess each column besides no_preprocessing_needed
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scale_columns = heavy_tailed + volatility_range_geometry
    #scale_columns = price_level + heavy_tailed + volatility_range_geometry
    scaler.fit(train[scale_columns])
    train[scale_columns] = scaler.transform(train[scale_columns])
    val[scale_columns] = scaler.transform(val[scale_columns])
    test[scale_columns] = scaler.transform(test[scale_columns])

    return train, val, test


# ===== 6. BASELINE MODELS =====
from sklearn.metrics import mean_absolute_error
# positive values for mae, best value is 0
from sklearn.metrics import mean_squared_error
# positive values for mse, best value is 0
from sklearn.metrics import root_mean_squared_error
# positive values for rmse, best value is 0
from sklearn.metrics import r2_score
# between -Inf and 1. best case is 1, worst case is -Inf. 0 means the model does no better than predicting the mean of y_true

# === Helper Functions === #
def plot_actual_vs_preds(actual, preds):
    plt.figure(figsize=(14, 6))
    plt.plot(actual, label="Actual", color="blue", alpha=0.7)
    plt.plot(preds, label="Predicted", color="red", alpha=0.7)

    plt.title("Actual vs Predicted Returns")
    plt.xlabel("Time (index)")
    plt.ylabel("Return")
    plt.legend()
    plt.grid(True)
    plt.show()


def calculate_losses(y_true, y_preds, name="set"):
    # Create a dictionary that holds all the necessary loss values
    losses = {}

    # See how much of the data is correctly predicted to go up/down and append to the dict
    losses["direction_accuracy"] = (np.sign(y_true) == np.sign(y_preds)).mean() * 100

    # Evaluate MAE, MSE, RMSE, and R^2 and append to the dict
    losses["MAE"] = mean_absolute_error(y_true, y_preds)
    losses["MSE"] = mean_squared_error(y_true, y_preds)
    losses["RMSE"] = root_mean_squared_error(y_true, y_preds)
    losses["R2"] = r2_score(y_true, y_preds)

    # Print losses
    print(losses)

# === 6.1. Naive Forecasting === #
def naive_forecast(data):
    # Assumption: the next value is to be the same with the previous value

    # Create the predictions column and drop the first since the column is shifted (get rid of NaN)
    data["preds"] = data["return (label)"].shift(1)
    data = data.drop(index=0)

    # Plot actual vs preds
    plot_actual_vs_preds(data["return (label)"], data["preds"])

    # Calculate losses
    calculate_losses(data["return (label)"], data["preds"], name="Naive Forecast")

    # Drop the preds column
    data = data.drop(columns={"preds"})

    return data

# === 6.2. Moving Average Forecasting === #
def moving_average_forecasting(data):
    # Assumption: the next value is to be the average of the last n values (n is taken to be 24 in this case to refer to the last day)

    # Create the predictions column and drop the first since the column is shifted (get rid of NaN)
    data["preds"] = data["return (label)"].rolling(window=24).mean().shift(1)
    data = data.iloc[24:]

    # Plot actual vs preds
    plot_actual_vs_preds(data["return (label)"], data["preds"])

    # Calculate losses
    calculate_losses(data["return (label)"], data["preds"], name="Moving Average Forecast")

    # Drop the preds column
    data = data.drop(columns={"preds"})

    return data


# === 6.3. Linear Regression === #
def linear_regression(train, val, test):

    # 1) Split the other features from the target feature (return (label))
    X_train = train.drop(columns={"open_time", "skip", "return (label)"})
    X_val = val.drop(columns={"open_time", "skip", "return (label)"})
    X_test = test.drop(columns={"open_time", "skip", "return (label)"})

    y_train = train["return (label)"]
    y_val = val["return (label)"]
    y_test = test["return (label)"]

    # Note: For Linear Regression models, val set isn't useful much, so it'll be used for evaluation purposes like the test set
    # 2) Make use of the Linear Regression model to predict
    from sklearn.linear_model import LinearRegression
    model = LinearRegression()
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    val_preds_series = pd.Series(val_preds, index=y_val.index)
    test_preds = model.predict(X_test)
    test_preds_series = pd.Series(test_preds, index=y_test.index)

    # 3) Plot preds
    plot_actual_vs_preds(y_train, train_preds)
    plot_actual_vs_preds(y_val, val_preds_series)
    plot_actual_vs_preds(y_test, test_preds_series)

    # 4) Calculate losses
    calculate_losses(y_train, train_preds, name="Train Set")
    calculate_losses(y_val, val_preds, name="Val Set")
    calculate_losses(y_test, test_preds, name="Test Set")

    return train, val, test

# === 6.4. ElasticNet === #
def elasticnet(train, val, test):
    # 1) Split the other features from the target feature (return (label))
    X_train = train.drop(columns={"open_time", "skip", "return (label)"})
    X_val = val.drop(columns={"open_time", "skip", "return (label)"})
    X_test = test.drop(columns={"open_time", "skip", "return (label)"})

    y_train = train["return (label)"]
    y_val = val["return (label)"]
    y_test = test["return (label)"]

    # 2) Make use of the ElasticNet model to predict
    from sklearn.linear_model import ElasticNet
    model = ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42)
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    val_preds_series = pd.Series(val_preds, index=y_val.index)
    test_preds = model.predict(X_test)
    test_preds_series = pd.Series(test_preds, index=y_test.index)

    # 3) Plot preds
    plot_actual_vs_preds(y_train, train_preds)
    plot_actual_vs_preds(y_val, val_preds_series)
    plot_actual_vs_preds(y_test, test_preds_series)

    # 4) Calculate losses
    calculate_losses(y_train, train_preds, name="Train Set")
    calculate_losses(y_val, val_preds, name="Val Set")
    calculate_losses(y_test, test_preds, name="Test Set")

    return train, val, test


# === 6.5. RandomForestRegressor === #
def random_forest_regressor(train, val, test):
    # 1) Split the other features from the target feature (return (label))
    X_train = train.drop(columns={"open_time", "skip", "return (label)"})
    X_val = val.drop(columns={"open_time", "skip", "return (label)"})
    X_test = test.drop(columns={"open_time", "skip", "return (label)"})

    y_train = train["return (label)"]
    y_val = val["return (label)"]
    y_test = test["return (label)"]

    # 2) Make use of the Random Forest model to predict
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, random_state=42, verbose=2)
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    val_preds_series = pd.Series(val_preds, index=y_val.index)
    test_preds = model.predict(X_test)
    test_preds_series = pd.Series(test_preds, index=y_test.index)

    # 3) Plot preds
    plot_actual_vs_preds(y_train, train_preds)
    plot_actual_vs_preds(y_val, val_preds_series)
    plot_actual_vs_preds(y_test, test_preds_series)

    # 4) Calculate losses
    calculate_losses(y_train, train_preds, name="Train Set")
    calculate_losses(y_val, val_preds, name="Val Set")
    calculate_losses(y_test, test_preds, name="Test Set")

    return train, val, test

# === 6.6. XGBoost Regressor === #
def xgboost_regressor(train, val, test):
    # 1) Split the other features from the target feature (return (label))
    X_train = train.drop(columns={"open_time", "skip", "return (label)"})
    X_val = val.drop(columns={"open_time", "skip", "return (label)"})
    X_test = test.drop(columns={"open_time", "skip", "return (label)"})

    y_train = train["return (label)"]
    y_val = val["return (label)"]
    y_test = test["return (label)"]

    # 2) Make use of the XGBoost model to predict
    import xgboost as xg
    model = xg.XGBRegressor(n_estimators=1500, learning_rate=0.05, max_depth=5, reg_alpha=0.5, reg_lambda=5, min_child_weight=8,
                            subsample=0.7, colsample_bytree=0.6, gamma=2, objective='reg:absoluteerror', random_state=42)
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    val_preds_series = pd.Series(val_preds, index=y_val.index)
    test_preds = model.predict(X_test)
    test_preds_series = pd.Series(test_preds, index=y_test.index)

    # 3) Plot preds
    plot_actual_vs_preds(y_train, train_preds)
    plot_actual_vs_preds(y_val, val_preds_series)
    plot_actual_vs_preds(y_test, test_preds_series)

    # 4) Calculate losses
    calculate_losses(y_train, train_preds, name="Train Set")
    calculate_losses(y_val, val_preds, name="Val Set")
    calculate_losses(y_test, test_preds, name="Test Set")

    return train, val, test

# === 6.7. LightGBM Regressor === #
def lightgbm_regressor(train, val, test):
    # 1) Split the other features from the target feature (return (label))
    X_train = train.drop(columns={"open_time", "skip", "return (label)"})
    X_val = val.drop(columns={"open_time", "skip", "return (label)"})
    X_test = test.drop(columns={"open_time", "skip", "return (label)"})

    y_train = train["return (label)"]
    y_val = val["return (label)"]
    y_test = test["return (label)"]

    # 2) Make use of the LightGBM model to predict
    import lightgbm as lgb
    model = lgb.LGBMRegressor(boosting='gbdt', learning_rate=0.04, num_boost_round=2500, max_depth=4, num_leaves=31, min_data_in_leaf=600,
                              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.3, lambda_l2=4, min_gain_to_split=0.5)
    model.fit(X_train, y_train)
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    val_preds_series = pd.Series(val_preds, index=y_val.index)
    test_preds = model.predict(X_test)
    test_preds_series = pd.Series(test_preds, index=y_test.index)

    # 3) Plot preds
    plot_actual_vs_preds(y_train, train_preds)
    plot_actual_vs_preds(y_val, val_preds_series)
    plot_actual_vs_preds(y_test, test_preds_series)

    # 4) Calculate losses
    calculate_losses(y_train, train_preds, name="Train Set")
    calculate_losses(y_val, val_preds, name="Val Set")
    calculate_losses(y_test, test_preds, name="Test Set")

    return train, val, test


def save_processed(df, name="xrp_hourly_features_v1"):
    """
    Save the fully processed dataset (features + labels) into data/processed
    as both Parquet and CSV. Prefers pyarrow; falls back gracefully.
    """
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / name

    # --- Parquet first ---
    parquet_ok = False
    # Try pyarrow
    try:
        import pyarrow  # noqa: F401
        df.to_parquet(f"{base}.parquet", engine="pyarrow", compression="zstd", index=False)
        print(f"[INFO] Saved Parquet via pyarrow: {base}.parquet  shape={df.shape}")
        parquet_ok = True
    except Exception as e:
        print(f"[WARN] pyarrow parquet save failed: {e}")

    # Try fastparquet if pyarrow path failed
    if not parquet_ok:
        try:
            import fastparquet  # noqa: F401
            df.to_parquet(f"{base}.parquet", engine="fastparquet", compression="zstd", index=False)
            print(f"[INFO] Saved Parquet via fastparquet: {base}.parquet  shape={df.shape}")
            parquet_ok = True
        except Exception as e:
            print(f"[WARN] fastparquet parquet save failed: {e}")

    if not parquet_ok:
        print("[WARN] Skipping Parquet (no engine available).")

    # --- Always write CSV too ---
    csv_path = f"{base}.csv"
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV: {csv_path}  shape={df.shape}")

if __name__ == "__main__":
    # unzip_data("2018-05", "2025-07")
    binance_data = gather_data("/Users/demirovic/PycharmProjects/xrp_predicter/data/raw/binance_monthly")
    binance_data = interpolation(binance_data)
    binance_data = feature_engineering(binance_data)
    binance_data = create_labels(binance_data)
    binance_data, train, val, test = create_splits(binance_data, tcol="open_time")
    print(binance_data, train, val, test)
    #train, val, test = preprocessing(train, val, test)
    #print(train.columns)


    # baseline modelling
    # 1) data = naive_forecast(binance_data)
    # 2) data = moving_average_forecasting(binance_data)
    # 3) train, val, test = linear_regression(train, val, test)
    # 4) train, val, test = elasticnet(train, val, test)
    # 5) train, val, test = random_forest_regressor(train, val, test)
    # 6) train, val, test = xgboost_regressor(train, val, test)
    # 7) train, val, test = lightgbm_regressor(train, val, test)

    # windowing
    # exp 1: window = 24, horizon = 1
    #train_windows, train_labels = make_windows(train, window=24, horizon=1)
    #val_windows, val_labels = make_windows(val, window=24, horizon=1)
    #test_windows, test_labels = make_windows(val, window=24, horizon=1)

    #model_1_eval = dense_1(train_windows, train_labels, val_windows, val_labels, test_windows, test_labels)

    train.to_parquet("train_np", index=False)
    val.to_parquet("val_np", index=False)
    test.to_parquet("test_np", index=False)