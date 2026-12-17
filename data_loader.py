"""
data_loader.py
Carga, limpia y prepara los datos del proyecto Automatidata.
Todas las funciones están cacheadas para evitar recálculos entre páginas.
"""
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner="Cargando datos…")
def load_raw() -> pd.DataFrame:
    """Lee los dos CSV y los une en un único DataFrame de 21 columnas."""
    df0 = pd.read_csv("2017_Yellow_Taxi_Trip_Data.csv")
    nyc = pd.read_csv("nyc_preds_means.csv")
    df = pd.concat([df0, nyc], axis=1)
    # Eliminar posibles columnas duplicadas
    df = df.loc[:, ~df.columns.duplicated()]
    return df


@st.cache_data(show_spinner="Preparando features…")
def load_features() -> pd.DataFrame:
    """
    Aplica toda la ingeniería de features del notebook:
    - Filtra solo tarjeta de crédito (payment_type == 1)
    - Calcula tip_percent y la variable objetivo generous (≥ 20 %)
    - Extrae hora, día de semana, mes, duración del viaje
    - Codifica store_and_fwd_flag como binario
    """
    df = load_raw()
    df1 = df[df["payment_type"] == 1].copy()

    # Variable objetivo ───────────────────────────────────────────────────
    df1["tip_percent"] = (
        df1["tip_amount"] / (df1["total_amount"] - df1["tip_amount"])
    ).round(3)
    df1["generous"] = (df1["tip_percent"] >= 0.20).astype(int)

    # Datetime features ───────────────────────────────────────────────────
    df1["tpep_pickup_datetime"]  = pd.to_datetime(df1["tpep_pickup_datetime"])
    df1["tpep_dropoff_datetime"] = pd.to_datetime(df1["tpep_dropoff_datetime"])

    df1["pickup_hour"]    = df1["tpep_pickup_datetime"].dt.hour
    df1["pickup_weekday"] = df1["tpep_pickup_datetime"].dt.dayofweek   # 0=lun
    df1["pickup_month"]   = df1["tpep_pickup_datetime"].dt.month
    df1["trip_duration"]  = (
        (df1["tpep_dropoff_datetime"] - df1["tpep_pickup_datetime"])
        .dt.total_seconds() / 60
    ).round(2)

    # Otras features útiles ───────────────────────────────────────────────
    df1["store_and_fwd_flag"] = (df1["store_and_fwd_flag"] == "Y").astype(int)
    df1["rush_hour"] = df1["pickup_hour"].apply(
        lambda h: 1 if (7 <= h <= 9 or 16 <= h <= 19) else 0
    )

    return df1


@st.cache_data(show_spinner="Preparando conjunto de modelado…")
def get_model_data():
    """
    Devuelve X (features) e y (target) listos para sklearn.
    Features seleccionadas: las mismas que usa el notebook oficial.
    """
    df1 = load_features()

    feature_cols = [
        "VendorID",
        "passenger_count",
        "trip_distance",
        "RatecodeID",
        "store_and_fwd_flag",
        "PULocationID",
        "DOLocationID",
        "fare_amount",
        "extra",
        "mta_tax",
        "tolls_amount",
        "improvement_surcharge",
        "total_amount",
        "mean_duration",
        "mean_distance",
        "predicted_fare",
        "pickup_hour",
        "pickup_weekday",
        "pickup_month",
        "trip_duration",
        "rush_hour",
    ]

    X = df1[feature_cols]
    y = df1["generous"]
    return X, y, feature_cols


# Mapas de etiquetas para visualizaciones ─────────────────────────────────────
WEEKDAY_NAMES = {
    0: "Lunes", 1: "Martes", 2: "Miércoles",
    3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo",
}

MONTH_NAMES = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr",
    5: "May", 6: "Jun", 7: "Jul", 8: "Ago",
    9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}

PAYMENT_LABELS = {
    1: "Tarjeta de crédito", 2: "Efectivo", 3: "Sin cargo",
    4: "Impugnación", 5: "Desconocido", 6: "Viaje anulado",
}
