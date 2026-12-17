"""
streamlit_app.py
Punto de entrada de la aplicación PACE — Automatidata NYC Taxi Tip Prediction.
"""
import streamlit as st

st.set_page_config(
    page_title="PACE · Automatidata",
    page_icon=":material/local_taxi:",
    layout="wide",
    initial_sidebar_state="expanded",
)

page = st.navigation(
    [
        st.Page("app_pages/inicio.py",    title="Inicio",    icon=":material/home:"),
        st.Page("app_pages/plan.py",      title="Plan",      icon=":material/lightbulb:"),
        st.Page("app_pages/analyze.py",   title="Analyze",   icon=":material/search:"),
        st.Page("app_pages/construct.py", title="Construct", icon=":material/build:"),
        st.Page("app_pages/execute.py",   title="Execute",   icon=":material/rocket_launch:"),
    ],
    position="top",
)

# Cabecera compartida
st.markdown(
    "<span style='color:#F5A623;font-weight:600;font-size:0.85rem;letter-spacing:0.08em'>"
    "PACE · AUTOMATIDATA · NYC TLC</span>",
    unsafe_allow_html=True,
)

page.run()
