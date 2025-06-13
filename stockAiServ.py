import os
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import google.generativeai as genai

# ================
# CONFIGURACIÓN FLASK
# ================
app = Flask(__name__)
CORS(app)

ultima_respuesta = {"respuesta": ""}

# ========================
# CONFIGURAR GEMINI API
# ========================
api_key = "AIzaSyBMeZcScWCo6R1oHmejdGIFe3HZnUpJE54"
if not api_key:
    raise ValueError("La API Key de Gemini no está configurada.")
genai.configure(api_key=api_key)

# ===========================
# FUNCIÓN PARA GENERAR DATOS FAKE DE UN CLIENTE
# ===========================
def generar_datos_cliente(cliente_id):
    np.random.seed(hash(cliente_id) % 2**32)  # Distinto para cada cliente
    productos = [
        "Mouse inalámbrico", "Teclado mecánico", "Monitor 24\"", "Auriculares gamer",
        "Laptop i5", "Tablet Android", "Impresora multifunción", "Router Wi-Fi 6",
        "Webcam HD", "Disco externo 1TB"
    ]
    df = pd.DataFrame({
        "producto": productos,
        "stock_actual": np.random.randint(5, 50, size=len(productos)),
        "ventas_ultimos_7_dias": np.random.randint(3, 30, size=len(productos)),
    })
    df["reabastecer"] = df["stock_actual"] < df["ventas_ultimos_7_dias"]
    return df

# ==========================================
# ENTRENAR O CARGAR MODELO SEGÚN cliente_id
# ==========================================
def obtener_modelo_para_cliente(cliente_id, df_cliente):
    modelo_path = f"modelos/modelo_{cliente_id}.pkl"

    if os.path.exists(modelo_path):
        model = joblib.load(modelo_path)
    else:
        X = df_cliente[["stock_actual", "ventas_ultimos_7_dias"]]
        y = df_cliente["reabastecer"]
        model = RandomForestClassifier()
        model.fit(X, y)
        os.makedirs("modelos", exist_ok=True)
        joblib.dump(model, modelo_path)
    return model

# ===========================
# USO DE GEMINI PARA RESPONDER
# ===========================
def responder_con_gemini(pregunta_usuario, info_restock):
    system_prompt = (
        "Sos un experto en gestión de stock y reabastecimiento. Respondé de forma formal y precisa. "
        "Utilizá los siguientes datos de inventario:\n\n"
    )
    contenido = system_prompt + info_restock

    try:
        model = genai.GenerativeModel(model_name="gemma-3-1b-it")
        respuesta = model.generate_content(f"{pregunta_usuario}\n\n{contenido}")
        return respuesta.text
    except Exception as e:
        return f"⚠️ Error al comunicarse con Gemini: {str(e)}"

# ========================
# CALCULAR INFORME DE RESTOCK
# ========================
def calcular_cantidad_a_pedir(stock, ventas):
    proyeccion = int(ventas * 2 * 1.2)
    return max(0, proyeccion - stock)

def obtener_informe_restock(df_cliente, model):
    X = df_cliente[["stock_actual", "ventas_ultimos_7_dias"]]
    predicciones = model.predict(X)
    df_cliente["prediccion_restock"] = predicciones

    sugerencias = df_cliente[df_cliente["prediccion_restock"] == True]
    if sugerencias.empty:
        return "No hay productos que necesiten reabastecimiento por el momento."

    detalles = "📦 Productos sugeridos para reabastecer:\n"
    for _, row in sugerencias.iterrows():
        cantidad = calcular_cantidad_a_pedir(row["stock_actual"], row["ventas_ultimos_7_dias"])
        detalles += f"- {row['producto']}: pedir {cantidad} unidades (stock: {row['stock_actual']}, ventas: {row['ventas_ultimos_7_dias']})\n"
    return detalles

# ===================================
# RUTA POST PARA PREGUNTAR POR CLIENTE
# ===================================
@app.route('/preguntar/<cliente_id>', methods=['POST'])
def preguntar(cliente_id):
    data = request.get_json()
    pregunta = data.get("pregunta", "")

    if not pregunta:
        return jsonify({"error": "Falta el campo 'pregunta'."}), 400

    # Paso 1: generar datos fake del cliente
    df_cliente = generar_datos_cliente(cliente_id)

    # Paso 2: cargar o entrenar modelo
    model = obtener_modelo_para_cliente(cliente_id, df_cliente)

    # Paso 3: generar reporte
    info = obtener_informe_restock(df_cliente, model)

    # Paso 4: obtener respuesta de Gemini
    respuesta = responder_con_gemini(pregunta, info)

    ultima_respuesta["respuesta"] = respuesta

    return jsonify({"respuesta": respuesta})

# ========================
# VER ÚLTIMA RESPUESTA
# ========================
@app.route('/respuesta', methods=['GET'])
def ver_respuesta():
    return jsonify(ultima_respuesta)

# ========================
# EJECUTAR FLASK
# ========================
if __name__ == "__main__":
    app.run(debug=True)
