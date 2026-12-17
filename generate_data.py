"""
generate_data.py
Genera los dos CSV de datos ficticios que usa la app PACE Automatidata.

Ejecutar una sola vez:
    python generate_data.py
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 22_699

# ── Fechas de recogida ──────────────────────────────────────────────────────
start = pd.Timestamp("2017-01-01")
end   = pd.Timestamp("2017-12-31")
seconds_range = int((end - start).total_seconds())
pickup_dt = start + pd.to_timedelta(
    RNG.integers(0, seconds_range, size=N), unit="s"
)

# Duración del viaje: entre 3 y 90 minutos
duration_min = RNG.integers(3, 90, size=N)
dropoff_dt = pickup_dt + pd.to_timedelta(duration_min, unit="m")

# ── Variables principales ───────────────────────────────────────────────────
vendor_id      = RNG.choice([1, 2], size=N)
passenger_cnt  = RNG.integers(1, 7, size=N)
trip_distance  = np.round(RNG.exponential(scale=3.0, size=N).clip(0.1, 40), 2)
ratecode_id    = RNG.choice([1, 2, 3, 4, 5, 6], size=N,
                             p=[0.90, 0.04, 0.02, 0.01, 0.02, 0.01])
store_fwd      = RNG.choice(["N", "Y"], size=N, p=[0.98, 0.02])
pu_location_id = RNG.integers(1, 264, size=N)
do_location_id = RNG.integers(1, 264, size=N)
payment_type   = RNG.choice([1, 2, 3, 4, 5, 6], size=N,
                             p=[0.67, 0.30, 0.01, 0.01, 0.005, 0.005])

# ── Importes ────────────────────────────────────────────────────────────────
fare_amount = np.round(2.50 + trip_distance * 2.50 + duration_min * 0.35, 2)
extra       = np.where(
    (pickup_dt.hour >= 20) | (pickup_dt.hour < 6),
    RNG.choice([0.5, 1.0], size=N),
    0.0,
)
mta_tax   = np.full(N, 0.5)
tolls     = np.where(RNG.random(N) < 0.08, np.round(RNG.uniform(1, 10, N), 2), 0.0)
imp_sur   = np.full(N, 0.3)

# Propinas: solo para tarjeta de crédito (payment_type == 1)
tip_pct_draw = RNG.beta(2, 5, size=N)           # mayoría entre 0 y 0.4
tip_amount   = np.where(
    payment_type == 1,
    np.round(fare_amount * tip_pct_draw, 2),
    0.0,
)
total_amount = np.round(fare_amount + extra + mta_tax + tolls + imp_sur + tip_amount, 2)

# ── Unnamed index (imita el CSV original) ───────────────────────────────────
unnamed_col = RNG.integers(1_000_000, 200_000_000, size=N)

df0 = pd.DataFrame({
    "Unnamed: 0":             unnamed_col,
    "VendorID":               vendor_id,
    "tpep_pickup_datetime":   pickup_dt.strftime("%m/%d/%Y %I:%M:%S %p"),
    "tpep_dropoff_datetime":  dropoff_dt.strftime("%m/%d/%Y %I:%M:%S %p"),
    "passenger_count":        passenger_cnt,
    "trip_distance":          trip_distance,
    "RatecodeID":             ratecode_id,
    "store_and_fwd_flag":     store_fwd,
    "PULocationID":           pu_location_id,
    "DOLocationID":           do_location_id,
    "payment_type":           payment_type,
    "fare_amount":            fare_amount,
    "extra":                  extra,
    "mta_tax":                mta_tax,
    "tip_amount":             tip_amount,
    "tolls_amount":           tolls,
    "improvement_surcharge":  imp_sur,
    "total_amount":           total_amount,
})

df0.to_csv("2017_Yellow_Taxi_Trip_Data.csv", index=False)
print(f"✅  2017_Yellow_Taxi_Trip_Data.csv  — {len(df0):,} filas")

# ── nyc_preds_means ─────────────────────────────────────────────────────────
# Media de duración y distancia por ruta PU→DO (simuladas)
mean_duration  = np.round(duration_min * RNG.uniform(0.8, 1.2, N), 6)
mean_distance  = np.round(trip_distance * RNG.uniform(0.9, 1.1, N), 6)
predicted_fare = np.round(2.50 + mean_distance * 2.50 + mean_duration * 0.35, 6)

nyc = pd.DataFrame({
    "mean_duration":  mean_duration,
    "mean_distance":  mean_distance,
    "predicted_fare": predicted_fare,
})

nyc.to_csv("nyc_preds_means.csv", index=False)
print(f"✅  nyc_preds_means.csv            — {len(nyc):,} filas")
