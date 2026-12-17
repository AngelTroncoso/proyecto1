"""Página de inicio — resumen ejecutivo del proyecto."""
import streamlit as st

st.markdown("""
## Proyecto Automatidata — NYC Taxi Tip Prediction

**Cliente:** New York City Taxi & Limousine Commission (NYC TLC)  
**Empresa:** Automatidata  
**Objetivo:** Construir un modelo de clasificación que prediga si un pasajero dejará una propina **≥ 20 %** del total del viaje.
""")

col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.markdown("#### :material/groups: Partes interesadas")
        st.markdown("""
| Persona | Rol |
|---|---|
| **Juliana** | Jefa de Finanzas y Administración |
| **Titus** | Director de Operaciones |
| **Equipo NYC TLC** | Revisión técnica y operativa |
""")

with col2:
    with st.container(border=True):
        st.markdown("#### :material/dataset: Datos disponibles")
        st.markdown("""
- **22 699** registros de viajes en taxi amarillo (2017)
- Muestra de pagos con **tarjeta de crédito** (~15 265 registros)
- Variables temporales, geográficas, tarifarias y operativas
- Predicciones de tarifa del curso anterior incorporadas
""")

st.divider()

st.markdown("### :material/route: Marco PACE")

cols = st.columns(4, gap="small")
pace_items = [
    (":material/lightbulb:", "Plan",      "#F5A623",
     "Definir el problema, stakeholders, métricas de éxito y consideraciones éticas."),
    (":material/search:",    "Analyze",   "#4A90D9",
     "EDA interactivo: distribuciones, correlaciones y balance de clases."),
    (":material/build:",     "Construct", "#7ED321",
     "Ingeniería de features, entrenamiento de RF y XGBoost, comparación."),
    (":material/rocket_launch:", "Execute", "#D0021B",
     "Métricas finales, predictor interactivo y recomendaciones de negocio."),
]

for col, (icon, title, color, desc) in zip(cols, pace_items):
    with col:
        with st.container(border=True):
            st.markdown(f"### {icon} {title}")
            st.markdown(desc)

st.divider()

st.markdown("### :material/info: Cómo usar esta app")
st.markdown("""
Navega por las pestañas superiores siguiendo el flujo **P → A → C → E**.  
En la página **Construct** los modelos se entrenan automáticamente la primera vez  
y quedan en caché; las recargas posteriores son instantáneas.  
La página **Execute** incluye un predictor interactivo donde puedes ingresar  
los parámetros de un viaje y obtener la predicción en tiempo real.
""")
