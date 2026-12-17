"""Página Plan — etapa P del marco PACE."""
import streamlit as st
from data_loader import load_raw

st.markdown("""
## :material/lightbulb: Etapa Plan

La etapa de planificación establece el problema, los objetivos, las métricas
de evaluación y las consideraciones éticas antes de tocar los datos.
""")

# ── Problema y objetivo ───────────────────────────────────────────────────────
with st.container(border=True):
    st.markdown("### :material/flag: Definición del problema")
    st.markdown("""
**¿Qué se quiere resolver?**  
Identificar qué viajes recibirán una propina **superior al 20 %** del monto
del viaje, usando únicamente información disponible al momento del pago.

**¿Por qué el 20 %?**  
El umbral del 20 % es la convención estándar para una propina "generosa"
en EE. UU. Se calcula sobre el subtotal (tarifa base + extras), no sobre el
total con propina:

$$\\text{tip percent} = \\frac{\\text{tip amount}}{\\text{total amount} - \\text{tip amount}}$$

**Variable objetivo:** `generous` — binaria (1 = ≥ 20 %, 0 = < 20 %)
""")

# ── Métricas de éxito ─────────────────────────────────────────────────────────
with st.container(border=True):
    st.markdown("### :material/analytics: Métricas de evaluación")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Métricas principales**
| Métrica | Descripción |
|---|---|
| **F1-score** | Balance entre precisión y recall (métrica principal) |
| **ROC-AUC** | Capacidad discriminativa del modelo |
| **Accuracy** | Exactitud global |
""")
    with col2:
        st.markdown("""
**¿Por qué F1 como principal?**  
El dataset puede tener cierto desbalance de clases (~52 % generosos
vs ~48 % no generosos). El F1 pondera tanto los falsos positivos como
los falsos negativos, lo que lo hace más informativo que la exactitud
global en este contexto.
""")

# ── Consecuencias de errores ──────────────────────────────────────────────────
with st.container(border=True):
    st.markdown("### :material/warning: Consecuencias de los errores del modelo")

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("#### Falso negativo")
            st.markdown("""
El modelo predice que el cliente **no** dejará propina generosa,
pero en realidad sí lo hace.

**Impacto:** El conductor podría no priorizar ese viaje o ajustar
su servicio innecesariamente. Efecto moderado.
""")
    with col2:
        with st.container(border=True):
            st.markdown("#### Falso positivo")
            st.markdown("""
El modelo predice que el cliente **sí** dejará propina generosa,
pero en realidad no lo hace.

**Impacto:** El conductor ajusta expectativas al alza sin recibir
la propina esperada. Puede generar frustración o trato diferencial
injustificado.
""")

# ── Consideraciones éticas ────────────────────────────────────────────────────
with st.container(border=True):
    st.markdown("### :material/balance: Consideraciones éticas")

    st.warning(
        "El modelo **no debe usarse** para discriminar pasajeros ni para "
        "negar o degradar el servicio a quienes el modelo predice como "
        "\"no generosos\". Su propósito es analítico, no punitivo.",
        icon=":material/gavel:",
    )

    st.markdown("""
**Principios aplicados en este proyecto:**

1. **Privacidad:** Los datos son anónimos; no se expone información personal
   de conductores ni pasajeros.
2. **No discriminación:** El modelo no incluye variables de raza, género
   ni origen. Las zonas geográficas se usan como contexto operativo,
   no para perfilar personas.
3. **Transparencia:** Los resultados se explican con importancia de features
   y métricas de clasificación para facilitar la auditoría humana.
4. **Uso responsable:** Cualquier decisión operativa debe involucrar criterio
   humano; el modelo es una herramienta de apoyo, no de decisión automática.
""")

# ── Vista rápida de los datos ─────────────────────────────────────────────────
with st.expander(":material/table: Vista rápida del dataset crudo (primeras 10 filas)"):
    df = load_raw()
    st.dataframe(df.head(10), hide_index=True)
    st.caption(f"Dataset completo: **{len(df):,} filas × {df.shape[1]} columnas**")
