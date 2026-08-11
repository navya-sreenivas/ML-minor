import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_loader import fetch_stock_data
from feature_engineering import add_technical_indicators


def train_model(
    ticker: str = "AAPL",
    start: str = "2018-01-01",
    end: str = "2026-01-01",
):
    """Fetches data, performs feature engineering, trains a Random Forest model,

    and returns trained model, prediction results, and evaluation metrics.
    """
    # 1. Load and prepare data
    raw_df = fetch_stock_data(ticker, start, end)
    df = add_technical_indicators(raw_df)

    # 2. Select Features (X) and Target (y)
    features = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "SMA_10",
        "SMA_50",
        "EMA_20",
        "RSI",
        "MACD",
        "MACD_Signal",
        "Lag_1",
        "Lag_2",
        "Lag_3",
    ]
    X = df[features]
    y = df["Target"]

    # 3. Chronological Time-Series Split (80% Train, 20% Test)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # 4. Train Model
    model = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    # 5. Predictions & Evaluation
    predictions = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))

    metrics = {"RMSE": rmse, "MAE": mae, "R2": r2}

    # Prepare DataFrame with results for visual verification & Streamlit
    results_df = df.iloc[split_idx:].copy()
    results_df["Predicted_Target"] = predictions

    return model, results_df, metrics


if __name__ == "__main__":
    print("Training model...")
    model, results, metrics = train_model("AAPL", "2018-01-01", "2026-01-01")

    print("\n--- Model Evaluation Metrics ---")
    print(f"RMSE: {metrics['RMSE']:.2f}")
    print(f"MAE:  {metrics['MAE']:.2f}")
    print(f"R² Score: {metrics['R2']:.4f}")

    print("\n--- Sample Predictions ---")
    print(
        results[
            ["Date", "Close", "Target", "Predicted_Target"]
        ].tail()
    )