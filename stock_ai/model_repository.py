import hashlib
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


class ModelRepository:
    MIN_FEEDBACK_FOR_TRAINING = 20

    def __init__(self, models_dir="modelos"):
        self.models_dir = Path(models_dir)

    @staticmethod
    def validar_cliente_id(cliente_id):
        if not isinstance(cliente_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", cliente_id
        ):
            raise ValueError(
                "El identificador del cliente solo puede contener "
                "letras, números, guiones y guiones bajos."
            )

    def obtener_modelo_para_cliente(self, cliente_id, df_cliente):
        self.validar_cliente_id(cliente_id)
        modelo_path = self.models_dir / f"modelo_{cliente_id}.pkl"

        if modelo_path.exists():
            return joblib.load(modelo_path)

        features = df_cliente[["stock_actual", "ventas_ultimos_7_dias"]]
        objetivo = df_cliente["reabastecer"]
        model = RandomForestClassifier(random_state=42)
        model.fit(features, objetivo)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, modelo_path)
        return model

    def obtener_modelo_para_usuario(self, user_id):
        model_path = self._user_model_path(user_id)
        if not model_path.exists():
            return None
        return joblib.load(model_path)

    def entrenar_modelo_para_usuario(self, user_id, feedback_rows):
        self._user_model_path(user_id)
        feedback_count = len(feedback_rows)
        labels = [bool(row["should_restock"]) for row in feedback_rows]
        if (
            feedback_count < self.MIN_FEEDBACK_FOR_TRAINING
            or len(set(labels)) < 2
        ):
            return {"trained": False, "feedback_count": feedback_count}

        features = pd.DataFrame([
            {
                "producto": row["producto"],
                "stock_actual": row["stock_actual"],
                "ventas_ultimos_7_dias": row["ventas_ultimos_7_dias"],
            }
            for row in feedback_rows
        ])
        preprocess = ColumnTransformer(
            transformers=[
                ("producto", OneHotEncoder(handle_unknown="ignore"), ["producto"]),
                (
                    "cantidades",
                    "passthrough",
                    ["stock_actual", "ventas_ultimos_7_dias"],
                ),
            ]
        )
        model = make_pipeline(
            preprocess,
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
            ),
        )
        model.fit(features, labels)
        quantity_rows = [
            row for row in feedback_rows if bool(row["should_restock"])
        ]
        quantity_model = None
        if len(quantity_rows) >= 5:
            quantity_features = pd.DataFrame([
                {
                    "producto": row["producto"],
                    "stock_actual": row["stock_actual"],
                    "ventas_ultimos_7_dias": row["ventas_ultimos_7_dias"],
                }
                for row in quantity_rows
            ])
            quantity_preprocess = ColumnTransformer(
                transformers=[
                    (
                        "producto",
                        OneHotEncoder(handle_unknown="ignore"),
                        ["producto"],
                    ),
                    (
                        "cantidades",
                        "passthrough",
                        ["stock_actual", "ventas_ultimos_7_dias"],
                    ),
                ]
            )
            quantity_model = make_pipeline(
                quantity_preprocess,
                RandomForestRegressor(n_estimators=100, random_state=42),
            )
            quantity_model.fit(
                quantity_features,
                [row["cantidad_reponer"] for row in quantity_rows],
            )

        user_model = {
            "restock": model,
            "quantity": quantity_model,
        }
        model_path = self._user_model_path(user_id)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(user_model, model_path)
        return {
            "trained": True,
            "quantity_model_trained": quantity_model is not None,
            "feedback_count": feedback_count,
        }

    def _user_model_path(self, user_id):
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
            raise ValueError("Identificador de usuario inválido.")
        safe_id = hashlib.sha256(str(user_id).encode("ascii")).hexdigest()
        return self.models_dir / f"modelo_usuario_{safe_id}.pkl"
