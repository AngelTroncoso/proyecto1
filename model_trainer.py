"""
model_trainer.py
Entrenamiento cacheado de Random Forest y XGBoost.
Se usa @st.cache_resource para que los modelos persistan en memoria
y no se re-entrenen en cada rerun.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from data_loader import get_model_data


@st.cache_resource(show_spinner="Entrenando modelos (esto solo ocurre una vez)…")
def train_models():
    """
    Entrena RF y XGBoost, devuelve:
      - rf_model, xgb_model
      - X_test, y_test
      - metrics dict  {nombre: {accuracy, precision, recall, f1, roc_auc}}
      - feature_importances dict {nombre: pd.Series}
    """
    X, y, feature_cols = get_model_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Random Forest ───────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_leaf=4,
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # XGBoost ─────────────────────────────────────────────────────────────
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
        verbosity=0,
    )
    xgb.fit(X_train, y_train)

    # Métricas ────────────────────────────────────────────────────────────
    def metrics_for(model, name):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return {
            "model_name": name,
            "accuracy":   round(accuracy_score(y_test, y_pred), 4),
            "precision":  round(precision_score(y_test, y_pred), 4),
            "recall":     round(recall_score(y_test, y_pred), 4),
            "f1":         round(f1_score(y_test, y_pred), 4),
            "roc_auc":    round(roc_auc_score(y_test, y_prob), 4),
            "conf_matrix": confusion_matrix(y_test, y_pred),
            "y_pred":      y_pred,
            "y_prob":      y_prob,
        }

    metrics = {
        "Random Forest": metrics_for(rf, "Random Forest"),
        "XGBoost":       metrics_for(xgb, "XGBoost"),
    }

    # Importancia de features ─────────────────────────────────────────────
    fi = {
        "Random Forest": pd.Series(
            rf.feature_importances_, index=feature_cols
        ).sort_values(ascending=False),
        "XGBoost": pd.Series(
            xgb.feature_importances_, index=feature_cols
        ).sort_values(ascending=False),
    }

    return rf, xgb, X_test, y_test, metrics, fi, feature_cols
