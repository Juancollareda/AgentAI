from functools import wraps
import os
import re
import secrets

from flask import Flask, jsonify, request, session
from flask_cors import CORS
from werkzeug.security import check_password_hash, generate_password_hash

from stock_ai.demo_seed import seed_demo_users
from stock_ai.gemini_responder import GeminiResponder
from stock_ai.inventory import InventoryService
from stock_ai.model_repository import ModelRepository
from stock_ai.user_store import UserStore, UsernameTakenError


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return jsonify({"error": "Inicia sesión para continuar."}), 401
        return view(*args, **kwargs)

    return wrapped


def create_app(
    inventory_service=None,
    model_repository=None,
    responder=None,
    user_store=None,
):
    app = Flask(__name__)
    demo_mode = os.getenv("DEMO_MODE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    session_cookie_samesite = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")
    if session_cookie_samesite not in {"Lax", "Strict", "None"}:
        raise ValueError(
            "SESSION_COOKIE_SAMESITE debe ser Lax, Strict o None."
        )
    session_cookie_secure = os.getenv(
        "SESSION_COOKIE_SECURE",
        "false",
    ).strip().lower() in {"1", "true", "yes", "on"}
    if session_cookie_samesite == "None" and not session_cookie_secure:
        raise ValueError(
            "SESSION_COOKIE_SECURE debe ser true cuando "
            "SESSION_COOKIE_SAMESITE es None."
        )
    frontend_origins = [
        origin.strip()
        for origin in os.getenv(
            "FRONTEND_ORIGIN",
            "http://127.0.0.1:5173,http://localhost:5173",
        ).split(",")
        if origin.strip()
    ]

    CORS(
        app,
        supports_credentials=True,
        origins=frontend_origins,
    )
    app.config.update(
        SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32),
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE=session_cookie_samesite,
        SESSION_COOKIE_SECURE=session_cookie_secure,
    )

    inventory_service = inventory_service or InventoryService()
    model_repository = model_repository or ModelRepository()
    responder = responder or GeminiResponder()
    user_store = user_store or UserStore(
        os.getenv("STOCKAI_DATABASE_PATH", "data/agentai.sqlite3")
    )

    def current_user():
        return user_store.get_user_by_id(session.get("user_id"))

    def public_user(user):
        if user is None:
            return None
        feedback_count = user_store.get_feedback_count(user["id"])
        model = model_repository.obtener_modelo_para_usuario(user["id"])
        return {
            "id": user["id"],
            "username": user["username"],
            "plan": user["plan"],
            "feedback_count": feedback_count,
            "model_trained": model is not None,
            "quantity_model_trained": (
                isinstance(model, dict) and model.get("quantity") is not None
            ),
        }

    @app.errorhandler(413)
    def archivo_demasiado_grande(_error):
        return jsonify({"error": "El archivo no puede superar los 5 MB."}), 413

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/demo/seed")
    def crear_usuarios_demo():
        if not demo_mode:
            return jsonify({"error": "La generación de demo está desactivada."}), 404
        return jsonify({
            "accounts": seed_demo_users(user_store, model_repository),
        })

    @app.post("/auth/register")
    def register():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "El cuerpo debe ser un objeto JSON."}), 400

        username = data.get("username")
        password = data.get("password")
        if not isinstance(username, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{3,32}", username.strip()
        ):
            return jsonify({
                "error": (
                    "El usuario debe tener entre 3 y 32 caracteres: "
                    "letras, números, punto, guion o guion bajo."
                )
            }), 400
        if not isinstance(password, str) or not 6 <= len(password) <= 128:
            return jsonify({
                "error": "La contraseña debe tener entre 6 y 128 caracteres."
            }), 400

        username = username.strip()
        try:
            user = user_store.create_user(
                username,
                generate_password_hash(password),
            )
        except UsernameTakenError as exc:
            return jsonify({"error": str(exc)}), 409

        session.clear()
        session["user_id"] = user["id"]
        return jsonify({"user": public_user(user)}), 201

    @app.post("/auth/login")
    def login():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "El cuerpo debe ser un objeto JSON."}), 400

        username = data.get("username")
        password = data.get("password")
        if not isinstance(username, str) or not isinstance(password, str):
            return jsonify({"error": "Ingresa usuario y contraseña."}), 400

        user = user_store.get_user_by_username(username.strip())
        if user is None or not check_password_hash(
            user["password_hash"],
            password,
        ):
            return jsonify({"error": "Usuario o contraseña incorrectos."}), 401

        session.clear()
        session["user_id"] = user["id"]
        return jsonify({"user": public_user(user)})

    @app.get("/auth/me")
    @login_required
    def me():
        user = current_user()
        if user is None:
            session.clear()
            return jsonify({"error": "La sesión ya no es válida."}), 401
        return jsonify({"user": public_user(user)})

    @app.post("/auth/logout")
    def logout():
        session.clear()
        return jsonify({"ok": True})

    @app.get("/consultas")
    @login_required
    def consultas():
        return jsonify({
            "consultas": user_store.list_consultations(session["user_id"]),
        })

    @app.get("/decisiones")
    @login_required
    def decisiones():
        user = current_user()
        if user is None:
            session.clear()
            return jsonify({"error": "La sesión ya no es válida."}), 401
        decision_filter = request.args.get("decision", "all")
        if decision_filter not in {"all", "reponer", "no_reponer"}:
            return jsonify({"error": "El filtro de decisión no es válido."}), 400
        try:
            offset = int(request.args.get("offset", "0"))
        except ValueError:
            return jsonify({"error": "El desplazamiento debe ser un entero."}), 400
        if offset < 0:
            return jsonify({"error": "El desplazamiento no puede ser negativo."}), 400

        search = request.args.get("q", "").strip()
        if len(search) > 100:
            return jsonify({"error": "La búsqueda no puede superar 100 caracteres."}), 400
        is_premium = user["plan"] == "premium"
        if not is_premium and (
            search or decision_filter != "all" or offset != 0
        ):
            return jsonify({
                "error": (
                    "La búsqueda, los filtros y el historial completo "
                    "están disponibles en Premium."
                )
            }), 403
        should_restock = (
            True if decision_filter == "reponer"
            else False if decision_filter == "no_reponer"
            else None
        )
        decisions, total = user_store.list_decisions(
            session["user_id"],
            search=search,
            decision=should_restock,
            limit=50 if is_premium else 20,
            offset=offset,
        )
        return jsonify({
            "decisiones": decisions,
            "total": total,
        })

    @app.post("/inventario/validar")
    @login_required
    def validar_archivo_inventario():
        archivo = request.files.get("archivo")
        if archivo is None or not archivo.filename:
            return jsonify({"error": "Selecciona un archivo CSV o XLSX."}), 400

        try:
            inventario = inventory_service.leer_archivo_inventario(
                archivo.filename,
                archivo.read(),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        records = inventario[
            list(inventory_service.COLUMNAS_INVENTARIO)
        ].to_dict(orient="records")
        return jsonify({"cantidad": len(records), "inventario": records})

    @app.post("/preguntar/<cliente_id>")
    @login_required
    def preguntar(cliente_id):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "El cuerpo debe ser un objeto JSON."}), 400

        pregunta = data.get("pregunta")
        if not isinstance(pregunta, str) or not pregunta.strip():
            return jsonify({"error": "Falta el campo 'pregunta'."}), 400

        try:
            model_repository.validar_cliente_id(cliente_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if "inventario" in data:
            try:
                df_cliente = inventory_service.validar_inventario(
                    data["inventario"]
                )
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        else:
            df_cliente = inventory_service.generar_datos_cliente(cliente_id)

        user_id = session["user_id"]
        model = model_repository.obtener_modelo_para_usuario(user_id)
        recomendaciones = inventory_service.obtener_recomendaciones_restock(
            df_cliente,
            model,
        )
        info = inventory_service.obtener_informe_restock(
            df_cliente,
            model,
            recomendaciones,
        )
        respuesta = responder.responder(pregunta.strip(), info)
        inventory_records = df_cliente[
            list(inventory_service.COLUMNAS_INVENTARIO)
        ].to_dict(orient="records")
        consultation_id = user_store.save_consultation(
            user_id,
            cliente_id,
            pregunta.strip(),
            respuesta,
            inventory_records,
        )

        return jsonify({
            "respuesta": respuesta,
            "consulta_id": consultation_id,
            "modelo_personalizado": model is not None,
            "analisis_modelo": {
                "modelo": "personal" if model is not None else "regla_base",
                "productos_analizados": len(df_cliente),
                "recomendaciones": recomendaciones,
            },
        })

    @app.post("/consultas/<int:consultation_id>/feedback")
    @login_required
    def feedback(consultation_id):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "El cuerpo debe ser un objeto JSON."}), 400

        try:
            feedback_count = user_store.save_feedback(
                session["user_id"],
                consultation_id,
                data.get("items"),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        training = model_repository.entrenar_modelo_para_usuario(
            session["user_id"],
            user_store.get_training_feedback(session["user_id"]),
        )
        return jsonify({
            "feedback_count": feedback_count,
            "model_trained": training["trained"],
            "quantity_model_trained": training.get(
                "quantity_model_trained",
                False,
            ),
            "training_threshold": model_repository.MIN_FEEDBACK_FOR_TRAINING,
        })

    return app
