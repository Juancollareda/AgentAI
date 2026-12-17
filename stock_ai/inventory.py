import hashlib
from io import BytesIO
import math
from pathlib import Path

import numpy as np
import pandas as pd


class InventoryService:
    MAX_PRODUCTOS = 1000
    COLUMNAS_INVENTARIO = (
        "producto",
        "stock_actual",
        "ventas_ultimos_7_dias",
    )

    PRODUCTOS = (
        "Mouse inalámbrico",
        "Teclado mecánico",
        'Monitor 24"',
        "Auriculares gamer",
        "Laptop i5",
        "Tablet Android",
        "Impresora multifunción",
        "Router Wi-Fi 6",
        "Webcam HD",
        "Disco externo 1TB",
    )

    def generar_datos_cliente(self, cliente_id):
        seed = int.from_bytes(
            hashlib.sha256(cliente_id.encode("utf-8")).digest()[:4],
            byteorder="big",
        )
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({
            "producto": self.PRODUCTOS,
            "stock_actual": rng.integers(5, 50, size=len(self.PRODUCTOS)),
            "ventas_ultimos_7_dias": rng.integers(3, 30, size=len(self.PRODUCTOS)),
        })
        df["reabastecer"] = (
            df["stock_actual"] < df["ventas_ultimos_7_dias"]
        )
        return df

    def validar_inventario(self, records):
        if not isinstance(records, list) or not records:
            raise ValueError("El inventario debe contener al menos un producto.")
        if len(records) > self.MAX_PRODUCTOS:
            raise ValueError(
                f"El inventario no puede superar {self.MAX_PRODUCTOS} productos."
            )

        productos = []
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(f"La fila {index} debe ser un objeto.")

            nombre = record.get("producto")
            if not isinstance(nombre, str) or not nombre.strip():
                raise ValueError(
                    f"La fila {index} requiere un nombre de producto."
                )

            stock = self._validar_cantidad(record.get("stock_actual"), "stock_actual", index)
            ventas = self._validar_cantidad(
                record.get("ventas_ultimos_7_dias"),
                "ventas_ultimos_7_dias",
                index,
            )
            productos.append({
                "producto": nombre.strip(),
                "stock_actual": stock,
                "ventas_ultimos_7_dias": ventas,
                "reabastecer": stock < ventas,
            })

        return pd.DataFrame(productos, columns=[
            *self.COLUMNAS_INVENTARIO,
            "reabastecer",
        ])

    def leer_archivo_inventario(self, filename, content):
        extension = Path(filename).suffix.lower()
        if extension not in {".csv", ".xlsx"}:
            raise ValueError("El archivo debe ser CSV o XLSX.")
        if not content:
            raise ValueError("El archivo está vacío.")

        try:
            if extension == ".csv":
                source = pd.read_csv(
                    BytesIO(content),
                    encoding="utf-8-sig",
                    sep=None,
                    engine="python",
                )
            else:
                source = pd.read_excel(
                    BytesIO(content),
                    engine="openpyxl",
                )
        except (ImportError, OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
            raise ValueError(
                "No se pudo leer el archivo. Verifica que sea un CSV o XLSX válido."
            ) from exc

        source.columns = [str(column).strip().lower() for column in source.columns]
        if len(set(source.columns)) != len(source.columns):
            raise ValueError("El archivo contiene nombres de columna duplicados.")

        missing = [
            column
            for column in self.COLUMNAS_INVENTARIO
            if column not in source.columns
        ]
        if missing:
            raise ValueError(
                f"Faltan estas columnas: {', '.join(missing)}."
            )

        records = source[list(self.COLUMNAS_INVENTARIO)].to_dict(orient="records")
        return self.validar_inventario(records)

    @staticmethod
    def _validar_cantidad(value, field, row_number):
        if isinstance(value, bool):
            raise ValueError(
                f"{field} en la fila {row_number} debe ser un entero no negativo."
            )
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{field} en la fila {row_number} debe ser un entero no negativo."
            ) from None
        if not math.isfinite(number) or number < 0 or not number.is_integer():
            raise ValueError(
                f"{field} en la fila {row_number} debe ser un entero no negativo."
            )
        return int(number)

    @staticmethod
    def calcular_cantidad_a_pedir(stock, ventas):
        proyeccion = int(ventas * 2 * 1.2)
        return max(0, proyeccion - stock)

    def obtener_recomendaciones_restock(self, df_cliente, model):
        if model is None:
            predicciones = np.asarray(df_cliente["reabastecer"], dtype=bool)
            predicciones_cantidad = None
        else:
            restock_model = model.get("restock") if isinstance(model, dict) else model
            quantity_model = model.get("quantity") if isinstance(model, dict) else None
            model_features = getattr(restock_model, "feature_names_in_", ())
            if "producto" in model_features:
                features = df_cliente[
                    ["producto", "stock_actual", "ventas_ultimos_7_dias"]
                ]
            else:
                features = df_cliente[["stock_actual", "ventas_ultimos_7_dias"]]
            predicciones = np.asarray(restock_model.predict(features), dtype=bool)
            predicciones_cantidad = (
                np.asarray(quantity_model.predict(features), dtype=float)
                if quantity_model is not None
                else None
            )
        recomendaciones = []
        for position in np.flatnonzero(predicciones):
            row = df_cliente.iloc[position]
            if predicciones_cantidad is None:
                cantidad = self.calcular_cantidad_a_pedir(
                    row["stock_actual"],
                    row["ventas_ultimos_7_dias"],
                )
            else:
                cantidad = max(1, int(round(predicciones_cantidad[position])))
            recomendaciones.append({
                "producto": str(row["producto"]),
                "stock_actual": int(row["stock_actual"]),
                "ventas_ultimos_7_dias": int(row["ventas_ultimos_7_dias"]),
                "cantidad_reponer": int(cantidad),
            })
        return recomendaciones

    def obtener_informe_restock(self, df_cliente, model, recomendaciones=None):
        if recomendaciones is None:
            recomendaciones = self.obtener_recomendaciones_restock(
                df_cliente,
                model,
            )
        if not recomendaciones:
            return "No hay productos que necesiten reabastecimiento por el momento."

        detalles = "📦 Productos sugeridos para reabastecer:\n"
        for item in recomendaciones:
            detalles += (
                f"- {item['producto']}: pedir {item['cantidad_reponer']} unidades "
                f"(stock: {item['stock_actual']}, "
                f"ventas: {item['ventas_ultimos_7_dias']})\n"
            )
        return detalles
