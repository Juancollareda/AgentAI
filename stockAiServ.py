import os
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import google.generativeai as genai

# ========================
# CONFIGURACIÓN DE FLASK
# ========================
app = Flask(__name__)
CORS(app)  # Permite peticiones desde otro origen (por ejemplo, frontend JS)

ultima_respuesta = {"respuesta": ""}  # Diccionario para guardar respuesta de Gemini

# ===============================
# CONFIGURAR API KEY DE GEMINI
# ===============================
api_key = "AIzaSyBMeZcScWCo6R1oHmejdGIFe3HZnUpJE54"
if not api_key:
    raise ValueError("La API Key de Gemini no está configurada.")
genai.configure(api_key=api_key)

# ==========================
# CREACIÓN DEL DATASET LOCAL
# ==========================
np.random.seed(42)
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

# =======================
# ENTRENAMIENTO DEL MODELO
# =======================
X = df[["stock_actual", "ventas_ultimos_7_dias"]]
y = df["reabastecer"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_rf = RandomForestClassifier()
model_rf.fit(X_train, y_train)
df["prediccion_restock"] = model_rf.predict(X)

# ===========================
# FUNCIÓN QUE USA GEMINI PRO
# ===========================
def responder_con_gemini(pregunta_usuario, info_restock):
    system_prompt = (
        "Sos un experto en gestión de stock y reabastecimiento. Respondé de forma formal y precisa. Utilizá los siguientes datos de inventario:\n\n"
    )
    contenido = system_prompt + info_restock

    try:
        model = genai.GenerativeModel(model_name="gemma-3-1b-it")
        respuesta = model.generate_content(f"{pregunta_usuario}\n\n{contenido}")
        return respuesta.text
    except Exception as e:
        return f"⚠️ Error al comunicarse con Gemini: {str(e)}"

# =====================
# INFORME DE RESTOCK
# =====================
def calcular_cantidad_a_pedir(stock, ventas):
    proyeccion = int(ventas * 2 * 1.2)
    return max(0, proyeccion - stock)

def obtener_informe_restock():
    sugerencias = df[df["prediccion_restock"] == True]
    if sugerencias.empty:
        return "No hay productos que necesiten reabastecimiento por el momento."

    detalles = "📦 Productos sugeridos para reabastecer:\n"
    for _, row in sugerencias.iterrows():
        cantidad = calcular_cantidad_a_pedir(row["stock_actual"], row["ventas_ultimos_7_dias"])
        detalles += f"- {row['producto']}: pedir {cantidad} unidades (stock: {row['stock_actual']}, ventas: {row['ventas_ultimos_7_dias']})\n"
    return detalles

# =======================
# RUTA POST PARA PREGUNTAR
# =======================
@app.route('/preguntar', methods=['POST'])
def preguntar():
    data = request.get_json()
    pregunta = data.get("pregunta", "")

    if not pregunta:
        return jsonify({"error": "Falta el campo 'pregunta'."}), 400

    info = obtener_informe_restock()
    respuesta = responder_con_gemini(pregunta, info)

    ultima_respuesta["respuesta"] = respuesta  # Guardamos la última respuesta

    return jsonify({"respuesta": respuesta})

# ========================
# RUTA GET PARA VER RESULTADO
# ========================
@app.route('/respuesta', methods=['GET'])
def ver_respuesta():
    return jsonify(ultima_respuesta)

# ========================
# EJECUCIÓN DEL SERVIDOR
# ========================
if __name__ == "__main__":
    app.run(debug=True)
