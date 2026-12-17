"""Página Construct — entrenamiento y comparación de modelos, etapa C del marco PACE."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import load_features, get_model_data
from model_trainer import train_models

st.markdown("""
## :material/build: Etapa Construct

Ingeniería de features, entrenamiento de los modelos y comparación de resultados.
""")

# ── Resumen de features ───────────────────────────────────────────────────────
with st.expander(":material/list_alt: Features utilizadas en el modelo", expanded=False):
    df1 = load_features()
    _, _, feature_cols = get_model_data()

    feat_desc = {
        "VendorID":               "Proveedor TPEP (1=CMT, 2=VeriFone)",
        "passenger_count":        "Número de pasajeros",
        "trip_distance":          "Distancia del viaje (millas)",
        "RatecodeID":             "Código de tarifa",
        "store_and_fwd_flag":     "Registro almacenado (Y/N → 1/0)",
        "PULocationID":           "Zona de recogida",
        "DOLocationID":           "Zona de destino",
        "fare_amount":            "Tarifa base (USD)",
        "extra":                  "Recargos extras (USD)",
        "mta_tax":                "Impuesto MTA (USD)",
        "tolls_amount":           "Peajes (USD)",
        "improvement_surcharge":  "Recargo de mejora (USD)",
        "total_amount":           "Importe total cobrado (USD)",
        "mean_duration":          "Duración media de ruta (min) — predicción previa",
        "mean_distance":          "Distancia media de ruta (mi) — predicción previa",
        "predicted_fare":         "Tarifa predicha por modelo anterior (USD)",
        "pickup_hour":            "Hora de recogida (0–23) — engineered",
        "pickup_weekday":         "Día de semana (0=lun) — engineered",
        "pickup_month":           "Mes (1–12) — engineered",
        "trip_duration":          "Duración real del viaje (min) — engineered",
        "rush_hour":              "Hora punta (1=sí) — engineered",
    }

    feat_df = pd.DataFrame(
        [{"Feature": f, "Descripción": feat_desc.get(f, "—")} for f in feature_cols]
    )
    st.dataframe(feat_df, hide_index=True)
    st.caption(
        f"**{len(feature_cols)} features** para **{len(df1):,} registros** "
        f"(división 80/20, estratificada por clase)."
    )

# ── Entrenamiento ─────────────────────────────────────────────────────────────
with st.spinner("Cargando modelos…"):
    rf, xgb, X_test, y_test, metrics, fi, feature_cols = train_models()

st.success(
    "Modelos entrenados correctamente. Los resultados quedan en caché.",
    icon=":material/check_circle:",
)

# ── Comparación de métricas ───────────────────────────────────────────────────
st.markdown("### :material/leaderboard: Comparación de modelos")

metric_rows = []
for name, m in metrics.items():
    metric_rows.append({
        "Modelo":     name,
        "Accuracy":   m["accuracy"],
        "Precision":  m["precision"],
        "Recall":     m["recall"],
        "F1-score":   m["f1"],
        "ROC-AUC":    m["roc_auc"],
    })
metric_df = pd.DataFrame(metric_rows)

best_f1 = metric_df.loc[metric_df["F1-score"].idxmax(), "Modelo"]

with st.container(horizontal=True):
    for _, row in metric_df.iterrows():
        with st.container(border=True):
            st.markdown(
                f"### {':material/trophy:' if row['Modelo'] == best_f1 else ':material/model_training:'}"
                f" {row['Modelo']}"
            )
            cols = st.columns(5)
            for col, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
                col.metric(key, f"{row[key]:.4f}")

st.caption(
    f":material/trophy: **{best_f1}** obtiene el mejor F1-score "
    f"({metric_df.loc[metric_df['Modelo']==best_f1,'F1-score'].values[0]:.4f})."
)

st.divider()

# ── Importancia de features ───────────────────────────────────────────────────
st.markdown("### :material/insights: Importancia de features")

col1, col2 = st.columns(2)

for col, model_name in zip([col1, col2], ["Random Forest", "XGBoost"]):
    with col:
        with st.container(border=True):
            st.markdown(f"**{model_name}**")
            fi_df = (
                fi[model_name]
                .head(15)
                .reset_index()
                .rename(columns={"index": "Feature", model_name: "Importancia", 0: "Importancia"})
            )
            fi_df.columns = ["Feature", "Importancia"]
            fi_chart = (
                alt.Chart(fi_df)
                .mark_bar(
                    color="#F5A623" if model_name == "Random Forest" else "#4A90D9",
                    opacity=0.85,
                )
                .encode(
                    alt.X("Importancia:Q", title="Importancia"),
                    alt.Y("Feature:N", sort="-x", title=""),
                    tooltip=["Feature", alt.Tooltip("Importancia:Q", format=".4f")],
                )
                .properties(height=380)
            )
            st.altair_chart(fi_chart, use_container_width=True)

st.divider()

# ── Matrices de confusión ─────────────────────────────────────────────────────
st.markdown("### :material/grid_on: Matrices de confusión (conjunto de prueba)")

col1, col2 = st.columns(2)

for col, model_name in zip([col1, col2], ["Random Forest", "XGBoost"]):
    with col:
        with st.container(border=True):
            st.markdown(f"**{model_name}**")
            cm = metrics[model_name]["conf_matrix"]
            labels = ["No generoso (0)", "Generoso (1)"]
            cm_df = pd.DataFrame(
                [
                    {"Real": labels[i], "Predicho": labels[j], "Conteo": int(cm[i, j])}
                    for i in range(2)
                    for j in range(2)
                ]
            )
            heatmap = (
                alt.Chart(cm_df)
                .mark_rect()
                .encode(
                    alt.X("Predicho:N", title="Predicho"),
                    alt.Y("Real:N", title="Real"),
                    alt.Color(
                        "Conteo:Q",
                        scale=alt.Scale(scheme="oranges"),
                        legend=alt.Legend(title="Conteo"),
                    ),
                    tooltip=["Real", "Predicho", "Conteo"],
                )
                .properties(height=220)
            )
            text_layer = (
                alt.Chart(cm_df)
                .mark_text(fontSize=18, fontWeight="bold")
                .encode(
                    alt.X("Predicho:N"),
                    alt.Y("Real:N"),
                    alt.Text("Conteo:Q"),
                    color=alt.value("white"),
                )
            )
            st.altair_chart(heatmap + text_layer, use_container_width=True)

# ── Parámetros de los modelos ─────────────────────────────────────────────────
with st.expander(":material/settings: Hiperparámetros utilizados"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Random Forest**")
        st.code("""
RandomForestClassifier(
    n_estimators   = 100,
    max_depth      = 10,
    min_samples_leaf = 4,
    random_state   = 42,
    n_jobs         = -1,
)
""", language="python")
    with col2:
        st.markdown("**XGBoost**")
        st.code("""
XGBClassifier(
    n_estimators    = 200,
    max_depth       = 6,
    learning_rate   = 0.08,
    subsample       = 0.8,
    colsample_bytree = 0.8,
    eval_metric     = "logloss",
    random_state    = 42,
)
""", language="python")
