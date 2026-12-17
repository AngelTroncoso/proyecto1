"""Página Execute — resultados finales, predictor interactivo y recomendaciones. Etapa E del marco PACE."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import load_features, WEEKDAY_NAMES, MONTH_NAMES
from model_trainer import train_models

# ── Cargar modelos ────────────────────────────────────────────────────────────
rf, xgb, X_test, y_test, metrics, fi, feature_cols = train_models()

st.markdown("""
## :material/rocket_launch: Etapa Execute

Resultados finales, predictor interactivo por viaje y recomendaciones de negocio.
""")

# ── Resumen de métricas finales ───────────────────────────────────────────────
st.markdown("### :material/leaderboard: Métricas finales del modelo seleccionado")

best_name = max(metrics, key=lambda k: metrics[k]["f1"])
best = metrics[best_name]

with st.container(border=True):
    st.markdown(
        f"#### :material/trophy: Modelo seleccionado: **{best_name}**  "
        f"*(mejor F1-score en conjunto de prueba)*"
    )
    cols = st.columns(5)
    labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    values = [best["accuracy"], best["precision"], best["recall"], best["f1"], best["roc_auc"]]
    for col, lbl, val in zip(cols, labels, values):
        col.metric(lbl, f"{val:.4f}", border=True)

st.divider()

# ── Predictor interactivo ─────────────────────────────────────────────────────
st.markdown("### :material/touch_app: Predictor interactivo")
st.markdown(
    "Ingresa los parámetros de un viaje y los modelos predicen si el pasajero "
    "dejará una propina **≥ 20 %**."
)

df1 = load_features()

col_inp1, col_inp2, col_inp3 = st.columns(3)

with col_inp1:
    with st.container(border=True):
        st.markdown("**:material/directions_car: Viaje**")
        trip_distance = st.slider("Distancia (millas)", 0.1, 30.0, 3.0, 0.1)
        fare_amount   = st.slider("Tarifa base (USD)", 2.5, 80.0, 12.0, 0.5)
        trip_duration = st.slider("Duración del viaje (min)", 1, 90, 15)
        passenger_count = st.selectbox("Pasajeros", [1, 2, 3, 4, 5, 6], index=0)

with col_inp2:
    with st.container(border=True):
        st.markdown("**:material/schedule: Tiempo**")
        pickup_hour    = st.slider("Hora de recogida", 0, 23, 9)
        pickup_weekday = st.selectbox(
            "Día de semana",
            options=list(WEEKDAY_NAMES.keys()),
            format_func=lambda d: WEEKDAY_NAMES[d],
            index=0,
        )
        pickup_month = st.selectbox(
            "Mes",
            options=list(MONTH_NAMES.keys()),
            format_func=lambda m: MONTH_NAMES[m],
            index=0,
        )

with col_inp3:
    with st.container(border=True):
        st.markdown("**:material/location_on: Ruta y operación**")
        pu_location = st.number_input("Zona de recogida (ID)", 1, 263, 100)
        do_location = st.number_input("Zona de destino (ID)", 1, 263, 231)
        vendor_id   = st.selectbox("Proveedor", [1, 2],
                                   format_func=lambda v: "CMT (1)" if v == 1 else "VeriFone (2)")
        ratecode_id = st.selectbox(
            "Código de tarifa",
            [1, 2, 3, 4, 5, 6],
            format_func=lambda r: {
                1: "Estándar", 2: "JFK", 3: "Newark",
                4: "Nassau/Westchester", 5: "Negociada", 6: "Grupo",
            }[r],
        )

# Calcular valores derivados
extra_val    = 1.0 if (20 <= pickup_hour or pickup_hour < 6) else 0.5 if (7 <= pickup_hour <= 9 or 16 <= pickup_hour <= 19) else 0.0
mta_val      = 0.5
imp_sur_val  = 0.3
tolls_val    = 0.0
mean_dur     = float(df1["mean_duration"].median())
mean_dist    = float(df1["mean_distance"].median())
pred_fare    = 2.5 + mean_dist * 2.5 + mean_dur * 0.35
rush_hour    = 1 if (7 <= pickup_hour <= 9 or 16 <= pickup_hour <= 19) else 0
total_amount = fare_amount + extra_val + mta_val + tolls_val + imp_sur_val

input_dict = {
    "VendorID":               vendor_id,
    "passenger_count":        passenger_count,
    "trip_distance":          trip_distance,
    "RatecodeID":             ratecode_id,
    "store_and_fwd_flag":     0,
    "PULocationID":           pu_location,
    "DOLocationID":           do_location,
    "fare_amount":            fare_amount,
    "extra":                  extra_val,
    "mta_tax":                mta_val,
    "tolls_amount":           tolls_val,
    "improvement_surcharge":  imp_sur_val,
    "total_amount":           total_amount,
    "mean_duration":          mean_dur,
    "mean_distance":          mean_dist,
    "predicted_fare":         pred_fare,
    "pickup_hour":            pickup_hour,
    "pickup_weekday":         pickup_weekday,
    "pickup_month":           pickup_month,
    "trip_duration":          trip_duration,
    "rush_hour":              rush_hour,
}

X_input = pd.DataFrame([input_dict])[feature_cols]

rf_pred   = rf.predict(X_input)[0]
rf_prob   = rf.predict_proba(X_input)[0, 1]
xgb_pred  = xgb.predict(X_input)[0]
xgb_prob  = xgb.predict_proba(X_input)[0, 1]

st.markdown("#### :material/insights: Resultado de la predicción")

pred_col1, pred_col2 = st.columns(2)

for pred_col, name, pred, prob, color in [
    (pred_col1, "Random Forest", rf_pred, rf_prob, "#F5A623"),
    (pred_col2, "XGBoost",       xgb_pred, xgb_prob, "#4A90D9"),
]:
    with pred_col:
        with st.container(border=True):
            verdict = "✅ Generoso (≥ 20 %)" if pred == 1 else "❌ No generoso (< 20 %)"
            st.markdown(f"**{name}**")
            st.markdown(f"### {verdict}")
            st.progress(float(prob), text=f"Probabilidad de propina generosa: **{prob:.1%}**")

            # Barra de probabilidad horizontal con Altair
            bar_df = pd.DataFrame({
                "categoria": ["Generoso", "No generoso"],
                "valor":     [prob, 1 - prob],
            })
            bar_chart = (
                alt.Chart(bar_df)
                .mark_bar(cornerRadiusEnd=6)
                .encode(
                    alt.X("valor:Q", title="Probabilidad", scale=alt.Scale(domain=[0, 1]),
                          axis=alt.Axis(format="%")),
                    alt.Y("categoria:N", title="", sort="-x"),
                    alt.Color(
                        "categoria:N",
                        scale=alt.Scale(
                            domain=["Generoso", "No generoso"],
                            range=[color, "#E0E0E0"],
                        ),
                        legend=None,
                    ),
                    alt.Text("valor:Q"),
                    tooltip=[
                        alt.Tooltip("categoria:N", title="Clase"),
                        alt.Tooltip("valor:Q", title="Probabilidad", format=".1%"),
                    ],
                )
                .properties(height=110)
            )
            text_layer = (
                alt.Chart(bar_df)
                .mark_text(align="left", dx=4, fontSize=13, fontWeight="bold")
                .encode(
                    alt.X("valor:Q"),
                    alt.Y("categoria:N", sort="-x"),
                    alt.Text("valor:Q", format=".1%"),
                    color=alt.value("#333333"),
                )
            )
            st.altair_chart(bar_chart + text_layer, use_container_width=True)

st.divider()

# ── Análisis de sensibilidad ──────────────────────────────────────────────────
st.markdown("### :material/tune: Sensibilidad a la distancia del viaje")

dist_range_sens = np.arange(0.5, 25.5, 0.5)
sens_rows = []
for d in dist_range_sens:
    row = input_dict.copy()
    row["trip_distance"] = d
    row["fare_amount"] = 2.5 + d * 2.5 + trip_duration * 0.35
    row["total_amount"] = row["fare_amount"] + extra_val + mta_val + tolls_val + imp_sur_val
    X_row = pd.DataFrame([row])[feature_cols]
    sens_rows.append({
        "distancia": d,
        "RF":  round(rf.predict_proba(X_row)[0, 1], 4),
        "XGB": round(xgb.predict_proba(X_row)[0, 1], 4),
    })

sens_df = pd.DataFrame(sens_rows)
sens_long = sens_df.melt("distancia", var_name="Modelo", value_name="Probabilidad")

with st.container(border=True):
    sens_chart = (
        alt.Chart(sens_long)
        .mark_line(strokeWidth=2.5)
        .encode(
            alt.X("distancia:Q", title="Distancia del viaje (millas)"),
            alt.Y("Probabilidad:Q", title="P(generoso)", scale=alt.Scale(domain=[0, 1])),
            alt.Color(
                "Modelo:N",
                scale=alt.Scale(domain=["RF", "XGB"], range=["#F5A623", "#4A90D9"]),
            ),
            tooltip=["distancia", "Modelo", alt.Tooltip("Probabilidad:Q", format=".3f")],
        )
        .properties(height=280)
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [trip_distance]}))
        .mark_rule(strokeDash=[5, 3], color="#D0021B", strokeWidth=1.5)
        .encode(alt.X("x:Q"))
    )
    st.altair_chart(sens_chart + rule, use_container_width=True)
    st.caption("La línea roja indica la distancia seleccionada en el predictor.")

st.divider()

# ── Recomendaciones de negocio ────────────────────────────────────────────────
st.markdown("### :material/recommend: Recomendaciones de negocio")

recs = [
    (
        ":material/schedule:",
        "Horarios pico de propinas",
        "El análisis horario revela franjas con mayor probabilidad de propinas generosas. "
        "Comunicar estos horarios a los conductores puede ayudarles a optimizar sus turnos.",
    ),
    (
        ":material/location_on:",
        "Zonas de alta generosidad",
        "Ciertas zonas de recogida y destino concentran más viajes con propinas ≥ 20 %. "
        "Integrar esta información en la app de despacho mejora las expectativas del conductor.",
    ),
    (
        ":material/directions_car:",
        "Duración y distancia",
        "Los modelos señalan que `fare_amount`, `total_amount` y `trip_distance` son "
        "predictores clave. Viajes más largos y de mayor valor tienden a generar propinas "
        "más generosas.",
    ),
    (
        ":material/gavel:",
        "Uso ético del modelo",
        "El modelo NO debe usarse para negar servicio ni discriminar pasajeros. "
        "Su propósito es informativo y de planificación, no de penalización.",
    ),
    (
        ":material/update:",
        "Mantenimiento del modelo",
        "Se recomienda re-entrenar el modelo cada trimestre con datos actualizados "
        "para capturar cambios en patrones de comportamiento de los pasajeros.",
    ),
]

for icon, title, desc in recs:
    with st.container(border=True):
        col_i, col_t = st.columns([0.05, 0.95])
        col_i.markdown(f"## {icon}")
        with col_t:
            st.markdown(f"**{title}**")
            st.markdown(desc)

st.divider()

# ── Resumen ejecutivo exportable ──────────────────────────────────────────────
with st.expander(":material/description: Resumen ejecutivo (para stakeholders)"):
    summary_text = f"""
# Resumen Ejecutivo — Modelo de Predicción de Propinas Generosas
## NYC Taxi & Limousine Commission — Automatidata (2017)

**Objetivo:** Predecir si un pasajero dejará una propina ≥ 20 % del valor del viaje.

**Datos:** {len(df1):,} registros de viajes pagados con tarjeta de crédito (2017).

**Mejor modelo:** {best_name}
| Métrica   | Valor  |
|-----------|--------|
| Accuracy  | {best["accuracy"]:.4f} |
| Precision | {best["precision"]:.4f} |
| Recall    | {best["recall"]:.4f} |
| F1-score  | {best["f1"]:.4f} |
| ROC-AUC   | {best["roc_auc"]:.4f} |

**Features más importantes:** `fare_amount`, `total_amount`, `trip_distance`, `mean_duration`.

**Conclusión:** El modelo alcanza un F1-score de {best["f1"]:.2%}, lo que indica una 
capacidad de clasificación sólida. Se recomienda su integración como herramienta de 
apoyo para los conductores, con revisión trimestral y supervisión humana en toda 
decisión operativa derivada de sus predicciones.
"""
    st.markdown(summary_text)
    st.download_button(
        label=":material/download: Descargar resumen (.txt)",
        data=summary_text,
        file_name="resumen_ejecutivo_pace.txt",
        mime="text/plain",
    )
