<div align="center">

# 🚕 NYC Taxi Tip Prediction
### Automatidata · New York City TLC

<img src="https://images.unsplash.com/photo-1534430480872-3498386e7856?w=900&q=80&auto=format&fit=crop" alt="NYC Taxi" width="800" style="border-radius:16px"/>

<br/>

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://proyecto1-automatidata.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-006600?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Descripción

Aplicación de machine learning desarrollada bajo el marco **PACE** (Plan · Analyze · Construct · Execute) para el cliente **New York City Taxi & Limousine Commission (NYC TLC)**.

El objetivo es **predecir si un pasajero dejará una propina ≥ 20 %** del valor del viaje, usando datos de viajes en taxi amarillo de 2017. La app permite explorar los datos de forma interactiva, comparar modelos y predecir en tiempo real.

---

## 🏗️ Estructura PACE

```
P  →  Plan       Definición del problema, stakeholders, ética y métricas
A  →  Analyze    EDA interactivo con filtros dinámicos y visualizaciones
C  →  Construct  Entrenamiento de Random Forest y XGBoost, comparación
E  →  Execute    Predictor interactivo, análisis de sensibilidad y recomendaciones
```

---

## 🚀 Stack tecnológico

<div>

| Capa               |     Tecnología              |
|--------------------|-----------------------------|
| 🖥️ **Frontend**   | Streamlit 1.63 · Altair 6.3 |
| 🤖 **Modelos**    | Random Forest · XGBoost     |
| 🔢 **Datos**      | Pandas 3.0 · NumPy 2.5      |
| ☁️ **Despliegue** | Streamlit Cloud             |

</div>

---

## 📊 Resultados del modelo

<div>

| Modelo                 | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|------------------------|----------|-----------|--------|----------|---------|
| 🌲 **Random Forest**   | 0.8178  |  0.8156   | 0.8614 | 0.8379    | 0.9027 |
| ⚡ **XGBoost**         | 0.9532  |  0.9467   | 0.9682 | **0.9573**| **0.9891** |

> 🏆 **XGBoost** es el modelo seleccionado con F1-score de **0.9573**

</div>

---

## 📁 Estructura del proyecto

```
proyecto1/
│
├── 📄 streamlit_app.py          # Punto de entrada principal
├── 📦 data_loader.py            # Carga y feature engineering (cacheado)
├── 🤖 model_trainer.py          # Entrenamiento RF & XGBoost (cacheado)
├── 🛠️  generate_data.py          # Generador de datos ficticios
│
├── 📊 2017_Yellow_Taxi_Trip_Data.csv
├── 📊 nyc_preds_means.csv
│
├── 📋 requirements.txt
├── 🎨 .streamlit/
│   └── config.toml              # Tema naranja/blanco
│
└── 📂 app_pages/
    ├── inicio.py                # 🏠 Resumen ejecutivo
    ├── plan.py                  # 💡 Etapa Plan
    ├── analyze.py               # 🔍 Etapa Analyze (EDA)
    ├── construct.py             # 🔧 Etapa Construct (modelos)
    └── execute.py               # 🚀 Etapa Execute (predictor)
```

---

## ⚙️ Instalación local

```bash
# 1. Clonar el repositorio
git clone https://github.com/AngelTroncoso/proyecto1.git
cd proyecto1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Generar los datos ficticios (solo la primera vez)
python generate_data.py

# 4. Lanzar la aplicación
streamlit run streamlit_app.py
```

---

## 🔍 Features del modelo

<div >

| Categoría     | Features |
|---------------|---------|
| 🚗 **Viaje** | `trip_distance`, `fare_amount`, `total_amount`, `trip_duration` |
| 🕐 **Tiempo** | `pickup_hour`, `pickup_weekday`, `pickup_month`, `rush_hour` |
| 📍 **Geografía** | `PULocationID`, `DOLocationID`, `RatecodeID` |
| 💰 **Tarifas** | `extra`, `mta_tax`, `tolls_amount`, `improvement_surcharge` |
| 🔮 **Predicciones previas** | `mean_duration`, `mean_distance`, `predicted_fare` |

</div>

---

## 🎯 Consideraciones éticas

> ⚠️ Este modelo es una **herramienta de apoyo analítico**, no de decisión automática.  
> No debe usarse para discriminar pasajeros ni para negar o degradar el servicio.  
> Toda decisión operativa derivada de sus predicciones requiere criterio humano.

---

## 👥 Stakeholders

| Persona         |                  Rol                         |
|-----------------|----------------------------------------------|
| **Juliana**     | Jefa de Finanzas y Administración — NYC TLC  |
| **Titus**       | Director de Operaciones — NYC TLC            |
| **Equipo Automatidata** | Desarrollo y análisis de datos       |

---

## 📄 Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo `LICENSE` para más detalles.

---

<div>

**Desarrollado con ❤️ por [Angel Troncoso](https://github.com/AngelTroncoso)**

[![GitHub](https://img.shields.io/badge/GitHub-AngelTroncoso-181717?style=flat-square&logo=github)](https://github.com/AngelTroncoso)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit)](https://proyecto1-automatidata.streamlit.app)

</div>
