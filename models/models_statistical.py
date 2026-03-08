"""
models_statistical.py — Statistical forecasting models.

Each model has a consistent interface:
    fit_predict(series, horizon, seasonal_period) -> np.array of length `horizon`

Models implemented:
    - Multiple AutoARIMA configurations with different parameter settings
    - Seasonal Naive baseline
"""

import numpy as np
import warnings

warnings.filterwarnings("ignore")


def seasonal_naive(series, horizon, seasonal_period):
    """
    Repeat the last seasonal cycle as the forecast.
    Used internally as a fallback when other models fail.
    """
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)

    forecast = np.zeros(horizon)
    for i in range(horizon):
        idx = len(series) - sp + (i % sp)
        if idx >= 0:
            forecast[i] = series[idx]
        else:
            forecast[i] = series[0]

    return forecast


def _make_auto_arima(
    max_season=24,
    stepwise=True,
    approximation=None,
    max_p=5,
    max_q=5,
    max_P=2,
    max_Q=2,
    max_d=2,
    max_D=1,
    method=None,
    seasonal=True,
    stationary=False,
    nmodels=94,
):
    """
    Factory function to create AutoARIMA variants with different configurations.
    
    Parameters:
    -----------
    max_season : int
        Maximum seasonal period before treating as non-seasonal
    stepwise : bool
        If True, use stepwise algorithm (faster). If False, fit more models.
    approximation : bool or None
        If True, use approximation for speed. None = auto-decide.
    max_p, max_q : int
        Maximum AR and MA orders for non-seasonal component
    max_P, max_Q : int  
        Maximum AR and MA orders for seasonal component
    max_d, max_D : int
        Maximum differencing orders
    method : str or None
        Fitting method: 'CSS', 'ML', or 'CSS-ML'. None = default.
    seasonal : bool
        Whether to fit seasonal models
    stationary : bool
        If True, restrict to stationary models (d=D=0)
    nmodels : int
        Maximum number of models to consider (for non-stepwise)
    """
    def auto_arima_variant(series, horizon, seasonal_period):
        from statsforecast import StatsForecast
        from statsforecast.models import AutoARIMA
        import pandas as pd

        series = np.asarray(series, dtype=float)
        sp = max(1, seasonal_period)

        # Cap seasonal period if needed
        effective_seasonal = seasonal
        if sp > max_season:
            sp = 1
            effective_seasonal = False

        # statsforecast expects a DataFrame with columns: unique_id, ds, y
        n = len(series)
        df = pd.DataFrame({
            "unique_id": ["ts"] * n,
            "ds": pd.RangeIndex(n),
            "y": series,
        })

        # Build AutoARIMA with specified configuration
        model_kwargs = {
            "season_length": sp if effective_seasonal else 1,
            "stepwise": stepwise,
            "max_p": max_p,
            "max_q": max_q,
            "max_P": max_P if effective_seasonal else 0,
            "max_Q": max_Q if effective_seasonal else 0,
            "max_d": max_d,
            "max_D": max_D if effective_seasonal else 0,
            "stationary": stationary,
            "nmodels": nmodels,
        }
        
        if approximation is not None:
            model_kwargs["approximation"] = approximation
        if method is not None:
            model_kwargs["method"] = method

        model = StatsForecast(
            models=[AutoARIMA(**model_kwargs)],
            freq=1,
            n_jobs=-1,  # Use all CPU cores
        )
        model.fit(df)
        forecast_df = model.predict(h=horizon)

        return forecast_df["AutoARIMA"].values.astype(float)
    
    return auto_arima_variant


# ---------------------------------------------------------------------------
# AutoARIMA Configurations to Test
# ---------------------------------------------------------------------------

STATISTICAL_MODELS = {
    # === BASELINE: Current default configuration ===
    "ARIMA_Base": _make_auto_arima(
        max_season=24,
        stepwise=True,
    ),
    
    # === SEASONAL PERIOD VARIATIONS ===
    # Higher seasonal cap for weekly data (sp=52)
    "ARIMA_Season52": _make_auto_arima(
        max_season=52,
        stepwise=True,
    ),
    
    # Full seasonal period support (no cap)
    "ARIMA_SeasonFull": _make_auto_arima(
        max_season=999,
        stepwise=True,
    ),
    
    # Non-seasonal model only
    "ARIMA_NoSeason": _make_auto_arima(
        max_season=1,
        seasonal=False,
    ),
    
    # === SEARCH STRATEGY VARIATIONS ===
    # Non-stepwise (exhaustive search, slower but potentially better)
    "ARIMA_Exhaustive": _make_auto_arima(
        max_season=24,
        stepwise=False,
        nmodels=200,
    ),
    
    # === APPROXIMATION VARIATIONS ===
    # Force approximation (faster)
    "ARIMA_Approx": _make_auto_arima(
        max_season=24,
        stepwise=True,
        approximation=True,
    ),
    
    # Force exact computation (slower but more accurate)
    "ARIMA_Exact": _make_auto_arima(
        max_season=24,
        stepwise=True,
        approximation=False,
    ),
    
    # === MODEL COMPLEXITY VARIATIONS ===
    # Higher order models (more complex patterns)
    "ARIMA_HighOrder": _make_auto_arima(
        max_season=24,
        stepwise=True,
        max_p=7,
        max_q=7,
        max_P=3,
        max_Q=3,
    ),
    
    # Lower order models (simpler, less overfitting)
    "ARIMA_LowOrder": _make_auto_arima(
        max_season=24,
        stepwise=True,
        max_p=3,
        max_q=3,
        max_P=1,
        max_Q=1,
    ),
    
    # === FITTING METHOD VARIATIONS ===
    # CSS method (Conditional Sum of Squares - faster)
    "ARIMA_CSS": _make_auto_arima(
        max_season=24,
        stepwise=True,
        method="CSS",
    ),
    
    # ML method (Maximum Likelihood - more accurate)
    "ARIMA_ML": _make_auto_arima(
        max_season=24,
        stepwise=True,
        method="ML",
    ),
    
    # === COMBINED OPTIMAL CONFIGURATIONS ===
    # Best for short series (conservative)
    "ARIMA_Short": _make_auto_arima(
        max_season=12,
        stepwise=True,
        max_p=3,
        max_q=3,
        max_P=1,
        max_Q=1,
        approximation=True,
    ),
    
    # Best for long series (more aggressive search)
    "ARIMA_Long": _make_auto_arima(
        max_season=52,
        stepwise=False,
        nmodels=150,
        max_p=5,
        max_q=5,
        approximation=False,
    ),
    
    # Stationary model (no differencing)
    "ARIMA_Stationary": _make_auto_arima(
        max_season=24,
        stepwise=True,
        stationary=True,
    ),
}


if __name__ == "__main__":
    # Quick test with synthetic seasonal data
    np.random.seed(42)
    t = np.arange(100)
    test_series = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.randn(100) * 3

    horizon = 12
    sp = 12

    print("=" * 60)
    print("Testing AutoARIMA configurations on synthetic data")
    print(f"Series length: {len(test_series)}, horizon: {horizon}, sp: {sp}")
    print("=" * 60)
    print()

    for name, model_fn in STATISTICAL_MODELS.items():
        try:
            import time
            start = time.perf_counter()
            pred = model_fn(test_series, horizon, sp)
            elapsed = time.perf_counter() - start
            print(f"{name:20s}: OK | Time: {elapsed:6.2f}s | First 3: {pred[:3].round(2)}")
        except Exception as e:
            print(f"{name:20s}: FAILED — {e}")
    
    print()
    print("All configurations tested.")
