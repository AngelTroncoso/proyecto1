"""Página Analyze — EDA interactivo, etapa A del marco PACE."""
import altair as alt
import pandas as pd
import streamlit as st

from data_loader import (
    load_features,
    WEEKDAY_NAMES,
    MONTH_NAMES,
    PAYMENT_LABELS,
    load_raw,
)

df1 = load_features()
df_raw = load_raw()

st.markdown("""
## :material/search: Etapa Analyze

Exploración de los datos antes de construir el modelo.
Usa los filtros de la barra lateral para segmentar el análisis.
""")

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### :material/filter_alt: Filtros EDA")

    months = sorted(df1["pickup_month"].unique())
    sel_months = st.multiselect(
        "Mes de recogida",
        options=months,
        default=months,
        format_func=lambda m: MONTH_NAMES[m],
    )

    hour_range = st.slider("Hora de recogida", 0, 23, (0, 23))

    dist_range = st.slider(
        "Distancia del viaje (millas)",
        0.0, float(df1["trip_distance"].quantile(0.99)),
        (0.0, float(df1["trip_distance"].quantile(0.95))),
    )

mask = (
    df1["pickup_month"].isin(sel_months)
    & df1["pickup_hour"].between(*hour_range)
    & df1["trip_distance"].between(*dist_range)
)
df_f = df1[mask]

st.caption(
    f"Mostrando **{len(df_f):,}** de **{len(df1):,}** registros "
    f"(pagos con tarjeta de crédito)"
)

# ── KPIs ──────────────────────────────────────────────────────────────────────
generous_pct = df_f["generous"].mean() * 100
avg_tip      = df_f["tip_amount"].mean()
avg_dist     = df_f["trip_distance"].mean()
avg_fare     = df_f["fare_amount"].mean()

with st.container(horizontal=True):
    st.metric("Propinas generosas", f"{generous_pct:.1f} %",
              border=True)
    st.metric("Propina media", f"$ {avg_tip:.2f}",
              border=True)
    st.metric("Distancia media", f"{avg_dist:.2f} mi",
              border=True)
    st.metric("Tarifa media", f"$ {avg_fare:.2f}",
              border=True)

st.divider()

# ── Tabs de análisis ──────────────────────────────────────────────────────────
tab_dist, tab_time, tab_geo, tab_corr, tab_target = st.tabs([
    ":material/bar_chart: Distribuciones",
    ":material/schedule: Temporal",
    ":material/location_on: Geográfico",
    ":material/hub: Correlaciones",
    ":material/ads_click: Variable objetivo",
])

# ── Tab 1: Distribuciones ─────────────────────────────────────────────────────
with tab_dist:
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**Distribución de tip_percent**")
            tip_hist = (
                alt.Chart(df_f[df_f["tip_percent"] <= 1.0])
                .mark_bar(color="#F5A623", opacity=0.8)
                .encode(
                    alt.X("tip_percent:Q", bin=alt.Bin(maxbins=40),
                          title="Porcentaje de propina"),
                    alt.Y("count():Q", title="Frecuencia"),
                    tooltip=["count()"],
                )
                .properties(height=260)
            )
            rule = (
                alt.Chart(pd.DataFrame({"x": [0.20]}))
                .mark_rule(color="#D0021B", strokeDash=[6, 3], strokeWidth=2)
                .encode(alt.X("x:Q"))
            )
            st.altair_chart(tip_hist + rule, use_container_width=True)
            st.caption("La línea roja marca el umbral del 20 %.")

    with col2:
        with st.container(border=True):
            st.markdown("**Distribución de distancia del viaje**")
            dist_hist = (
                alt.Chart(df_f[df_f["trip_distance"] <= dist_range[1]])
                .mark_bar(color="#4A90D9", opacity=0.8)
                .encode(
                    alt.X("trip_distance:Q", bin=alt.Bin(maxbins=40),
                          title="Distancia (millas)"),
                    alt.Y("count():Q", title="Frecuencia"),
                    tooltip=["count()"],
                )
                .properties(height=260)
            )
            st.altair_chart(dist_hist, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        with st.container(border=True):
            st.markdown("**Distribución de tarifa**")
            fare_hist = (
                alt.Chart(df_f[df_f["fare_amount"] <= df_f["fare_amount"].quantile(0.99)])
                .mark_bar(color="#7ED321", opacity=0.8)
                .encode(
                    alt.X("fare_amount:Q", bin=alt.Bin(maxbins=40),
                          title="Tarifa (USD)"),
                    alt.Y("count():Q", title="Frecuencia"),
                    tooltip=["count()"],
                )
                .properties(height=260)
            )
            st.altair_chart(fare_hist, use_container_width=True)

    with col4:
        with st.container(border=True):
            st.markdown("**Conteo por tipo de pago (dataset completo)**")
            pay_counts = (
                df_raw["payment_type"]
                .map(PAYMENT_LABELS)
                .value_counts()
                .reset_index()
                .rename(columns={"payment_type": "Tipo", "count": "Viajes"})
            )
            pay_bar = (
                alt.Chart(pay_counts)
                .mark_bar(color="#9B59B6", opacity=0.85)
                .encode(
                    alt.X("Viajes:Q"),
                    alt.Y("Tipo:N", sort="-x", title=""),
                    tooltip=["Tipo", "Viajes"],
                )
                .properties(height=260)
            )
            st.altair_chart(pay_bar, use_container_width=True)

# ── Tab 2: Temporal ───────────────────────────────────────────────────────────
with tab_time:
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**Propinas generosas por hora del día**")
            hourly = (
                df_f.groupby("pickup_hour")["generous"]
                .mean()
                .reset_index()
                .rename(columns={"generous": "pct_generoso", "pickup_hour": "hora"})
            )
            hourly["pct_generoso"] = (hourly["pct_generoso"] * 100).round(1)
            hour_chart = (
                alt.Chart(hourly)
                .mark_line(point=True, color="#F5A623", strokeWidth=2)
                .encode(
                    alt.X("hora:O", title="Hora del día"),
                    alt.Y("pct_generoso:Q", title="% propina ≥ 20 %", scale=alt.Scale(zero=False)),
                    tooltip=["hora", alt.Tooltip("pct_generoso:Q", title="% generoso")],
                )
                .properties(height=260)
            )
            st.altair_chart(hour_chart, use_container_width=True)

    with col2:
        with st.container(border=True):
            st.markdown("**Propinas generosas por día de la semana**")
            weekly = (
                df_f.groupby("pickup_weekday")["generous"]
                .mean()
                .reset_index()
                .rename(columns={"generous": "pct_generoso", "pickup_weekday": "dia"})
            )
            weekly["dia_nombre"] = weekly["dia"].map(WEEKDAY_NAMES)
            weekly["pct_generoso"] = (weekly["pct_generoso"] * 100).round(1)
            week_chart = (
                alt.Chart(weekly)
                .mark_bar(color="#4A90D9", opacity=0.85)
                .encode(
                    alt.X("dia_nombre:N", sort=list(WEEKDAY_NAMES.values()), title=""),
                    alt.Y("pct_generoso:Q", title="% propina ≥ 20 %"),
                    tooltip=["dia_nombre", alt.Tooltip("pct_generoso:Q", title="% generoso")],
                )
                .properties(height=260)
            )
            st.altair_chart(week_chart, use_container_width=True)

    with st.container(border=True):
        st.markdown("**Volumen de viajes por mes**")
        monthly = (
            df_f.groupby("pickup_month")
            .agg(viajes=("generous", "count"), generosos=("generous", "sum"))
            .reset_index()
        )
        monthly["mes"] = monthly["pickup_month"].map(MONTH_NAMES)
        monthly["pct"] = (monthly["generosos"] / monthly["viajes"] * 100).round(1)

        base = alt.Chart(monthly).encode(alt.X("mes:N", sort=list(MONTH_NAMES.values()), title=""))
        bars = base.mark_bar(color="#7ED321", opacity=0.75).encode(
            alt.Y("viajes:Q", title="Nº de viajes"),
            tooltip=["mes", "viajes", alt.Tooltip("pct:Q", title="% generoso")],
        )
        line = base.mark_line(color="#D0021B", strokeWidth=2, point=True).encode(
            alt.Y("pct:Q", title="% generoso", axis=alt.Axis(titleColor="#D0021B")),
        )
        monthly_chart = alt.layer(bars, line).resolve_scale(y="independent").properties(height=280)
        st.altair_chart(monthly_chart, use_container_width=True)

# ── Tab 3: Geográfico ─────────────────────────────────────────────────────────
with tab_geo:
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**Top 15 zonas de recogida con más propinas generosas**")
            top_pu = (
                df_f[df_f["generous"] == 1]
                .groupby("PULocationID")
                .size()
                .nlargest(15)
                .reset_index()
                .rename(columns={"PULocationID": "Zona PU", 0: "Generosos"})
            )
            top_pu["Zona PU"] = top_pu["Zona PU"].astype(str)
            pu_chart = (
                alt.Chart(top_pu)
                .mark_bar(color="#F5A623")
                .encode(
                    alt.X("Generosos:Q"),
                    alt.Y("Zona PU:N", sort="-x", title="Zona ID"),
                    tooltip=["Zona PU", "Generosos"],
                )
                .properties(height=380)
            )
            st.altair_chart(pu_chart, use_container_width=True)

    with col2:
        with st.container(border=True):
            st.markdown("**Top 15 zonas de destino con más propinas generosas**")
            top_do = (
                df_f[df_f["generous"] == 1]
                .groupby("DOLocationID")
                .size()
                .nlargest(15)
                .reset_index()
                .rename(columns={"DOLocationID": "Zona DO", 0: "Generosos"})
            )
            top_do["Zona DO"] = top_do["Zona DO"].astype(str)
            do_chart = (
                alt.Chart(top_do)
                .mark_bar(color="#4A90D9")
                .encode(
                    alt.X("Generosos:Q"),
                    alt.Y("Zona DO:N", sort="-x", title="Zona ID"),
                    tooltip=["Zona DO", "Generosos"],
                )
                .properties(height=380)
            )
            st.altair_chart(do_chart, use_container_width=True)

# ── Tab 4: Correlaciones ──────────────────────────────────────────────────────
with tab_corr:
    num_cols = [
        "trip_distance", "fare_amount", "tip_amount", "total_amount",
        "mean_duration", "mean_distance", "predicted_fare",
        "pickup_hour", "trip_duration", "tip_percent",
    ]
    corr = df_f[num_cols].corr().round(2)

    with st.container(border=True):
        st.markdown("**Mapa de correlaciones (Pearson)**")
        corr_long = (
            corr.reset_index()
            .melt(id_vars="index", var_name="variable", value_name="correlación")
            .rename(columns={"index": "feature"})
        )
        heatmap = (
            alt.Chart(corr_long)
            .mark_rect()
            .encode(
                alt.X("feature:N", title=""),
                alt.Y("variable:N", title=""),
                alt.Color(
                    "correlación:Q",
                    scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                    legend=alt.Legend(title="Correlación"),
                ),
                tooltip=["feature", "variable", "correlación"],
            )
            .properties(height=400)
        )
        text = (
            alt.Chart(corr_long)
            .mark_text(fontSize=9)
            .encode(
                alt.X("feature:N"),
                alt.Y("variable:N"),
                alt.Text("correlación:Q", format=".2f"),
                color=alt.condition(
                    "datum.correlación > 0.5 || datum.correlación < -0.5",
                    alt.value("white"),
                    alt.value("black"),
                ),
            )
        )
        st.altair_chart(heatmap + text, use_container_width=True)
        st.caption(
            "Alta correlación entre `fare_amount`, `total_amount`, "
            "`trip_distance` y `tip_amount` — esperado dado que la propina "
            "se calcula como porcentaje del subtotal."
        )

# ── Tab 5: Variable objetivo ──────────────────────────────────────────────────
with tab_target:
    gen_counts = df_f["generous"].value_counts().reset_index()
    gen_counts.columns = ["clase", "conteo"]
    gen_counts["etiqueta"] = gen_counts["clase"].map({1: "Generoso (≥ 20 %)", 0: "No generoso"})

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("**Balance de clases**")
            pie = (
                alt.Chart(gen_counts)
                .mark_arc(innerRadius=60)
                .encode(
                    alt.Theta("conteo:Q"),
                    alt.Color(
                        "etiqueta:N",
                        scale=alt.Scale(
                            domain=["Generoso (≥ 20 %)", "No generoso"],
                            range=["#F5A623", "#4A90D9"],
                        ),
                    ),
                    tooltip=["etiqueta", "conteo"],
                )
                .properties(height=300)
            )
            st.altair_chart(pie, use_container_width=True)
            for _, row in gen_counts.iterrows():
                pct = row["conteo"] / len(df_f) * 100
                st.metric(row["etiqueta"], f"{row['conteo']:,} ({pct:.1f} %)", border=True)

    with col2:
        with st.container(border=True):
            st.markdown("**tip_percent por clase (caja)**")
            box_data = df_f[df_f["tip_percent"] <= 0.6].copy()
            box_data["clase"] = box_data["generous"].map(
                {1: "Generoso", 0: "No generoso"}
            )
            box = (
                alt.Chart(box_data)
                .mark_boxplot(extent="min-max")
                .encode(
                    alt.X("clase:N", title=""),
                    alt.Y("tip_percent:Q", title="tip_percent",
                          scale=alt.Scale(zero=False)),
                    alt.Color(
                        "clase:N",
                        scale=alt.Scale(
                            domain=["Generoso", "No generoso"],
                            range=["#F5A623", "#4A90D9"],
                        ),
                        legend=None,
                    ),
                )
                .properties(height=300)
            )
            st.altair_chart(box, use_container_width=True)
