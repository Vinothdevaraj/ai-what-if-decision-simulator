
from whatif.forecast import WalmartForecaster

engine = WalmartForecaster.from_csv(
    "data/walmart_m5_weekly.csv"
)

print("Dataset loaded successfully")
print("Complete weeks:", len(engine.data))

results = engine.evaluate(test_size=26)

print("\nWALK-FORWARD MODEL EVALUATION")

for target, result in results.items():
    print(f"\nTarget: {target}")

    for name in ("seasonal_naive", "trend_seasonal"):
        scores = engine.metrics(
            result["actual"],
            result[name]
        )

        print(f"{name}: {scores}")
    from whatif.forecast import WalmartForecaster

engine = WalmartForecaster.from_csv(
    "data/walmart_m5_weekly.csv"
)

print("Dataset loaded successfully")
print("Complete weeks:", len(engine.data))
print("\n12-WEEK FORECAST")

forecasts = engine.forecast(horizon=12)

for target, forecast in forecasts.items():
    print(f"\n{target.upper()}")
    print(forecast.to_string(index=False))