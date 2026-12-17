from io import BytesIO
import sqlite3

import pandas as pd
import pytest

from stock_ai.app import create_app
from stock_ai.demo_seed import DEMO_PROFILES
from stock_ai.inventory import InventoryService
from stock_ai.model_repository import ModelRepository
from stock_ai.user_store import UserStore


def register_user(client, username="tester"):
    return client.post(
        "/auth/register",
        json={"username": username, "password": "test-password"},
    )


def test_existing_users_migrate_to_free_plan(tmp_path):
    database_path = tmp_path / "legacy-users.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO users (username, password_hash, created_at) "
            "VALUES (?, ?, ?)",
            ("legacy", "hash", "2025-01-01T00:00:00+00:00"),
        )

    user = UserStore(database_path).get_user_by_username("legacy")

    assert user["plan"] == "free"


def test_registration_cannot_self_assign_premium_plan(tmp_path):
    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        responder=object(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )
    client = app.test_client()
    response = client.post(
        "/auth/register",
        json={
            "username": "new-user",
            "password": "test-password",
            "plan": "premium",
        },
    )

    assert response.status_code == 201
    assert response.get_json()["user"]["plan"] == "free"


@pytest.fixture
def authenticated_client(tmp_path):
    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )
    app.config["TESTING"] = True
    client = app.test_client()
    assert register_user(client).status_code == 201
    return client


def test_calcular_cantidad_a_pedir():
    assert InventoryService.calcular_cantidad_a_pedir(stock=10, ventas=5) == 2
    assert InventoryService.calcular_cantidad_a_pedir(stock=20, ventas=5) == 0


def test_generar_datos_cliente_es_estable_entre_ejecuciones():
    service = InventoryService()

    first = service.generar_datos_cliente("cliente-1")
    second = service.generar_datos_cliente("cliente-1")

    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(service.generar_datos_cliente("cliente-2"))


def test_informe_incluye_productos_predichos():
    class FakeModel:
        def predict(self, features):
            return [True, False]

    inventario = pd.DataFrame({
        "producto": ["Mouse", "Teclado"],
        "stock_actual": [3, 20],
        "ventas_ultimos_7_dias": [5, 5],
    })

    informe = InventoryService().obtener_informe_restock(
        inventario,
        FakeModel(),
    )

    assert "Mouse: pedir 9 unidades" in informe
    assert "Teclado" not in informe
    assert InventoryService().obtener_recomendaciones_restock(
        inventario,
        FakeModel(),
    ) == [{
        "producto": "Mouse",
        "stock_actual": 3,
        "ventas_ultimos_7_dias": 5,
        "cantidad_reponer": 9,
    }]


def test_informe_sin_sugerencias():
    class FakeModel:
        def predict(self, features):
            return [False]

    inventario = pd.DataFrame({
        "producto": ["Mouse"],
        "stock_actual": [20],
        "ventas_ultimos_7_dias": [5],
    })

    informe = InventoryService().obtener_informe_restock(
        inventario,
        FakeModel(),
    )

    assert informe == (
        "No hay productos que necesiten reabastecimiento por el momento."
    )


def test_validar_inventario_normaliza_y_calcula_reabastecimiento():
    inventario = InventoryService().validar_inventario([
        {
            "producto": " Mouse ",
            "stock_actual": "3",
            "ventas_ultimos_7_dias": 5,
        },
        {
            "producto": "Teclado",
            "stock_actual": 20,
            "ventas_ultimos_7_dias": 5,
        },
    ])

    assert inventario["producto"].tolist() == ["Mouse", "Teclado"]
    assert inventario["reabastecer"].tolist() == [True, False]


def test_validar_inventario_rechaza_cantidades_invalidas():
    with pytest.raises(ValueError, match="entero no negativo"):
        InventoryService().validar_inventario([
            {
                "producto": "Mouse",
                "stock_actual": -1,
                "ventas_ultimos_7_dias": 5,
            }
        ])


def test_leer_archivo_inventario_csv():
    content = (
        "producto,stock_actual,ventas_ultimos_7_dias\n"
        "Mouse,3,5\n"
    ).encode("utf-8")

    inventory = InventoryService().leer_archivo_inventario(
        "inventario.csv",
        content,
    )

    assert inventory.iloc[0]["producto"] == "Mouse"
    assert inventory.iloc[0]["reabastecer"]


def test_leer_archivo_inventario_xlsx():
    source = BytesIO()
    pd.DataFrame({
        "producto": ["Teclado"],
        "stock_actual": [20],
        "ventas_ultimos_7_dias": [5],
    }).to_excel(source, index=False, engine="openpyxl")

    inventory = InventoryService().leer_archivo_inventario(
        "inventario.xlsx",
        source.getvalue(),
    )

    assert inventory.iloc[0]["producto"] == "Teclado"
    assert not inventory.iloc[0]["reabastecer"]


def test_model_repository_entrena_y_guarda(tmp_path):
    inventario = pd.DataFrame({
        "stock_actual": [2, 20, 3, 30],
        "ventas_ultimos_7_dias": [10, 4, 12, 5],
        "reabastecer": [True, False, True, False],
    })
    repository = ModelRepository(tmp_path)

    model = repository.obtener_modelo_para_cliente("cliente-1", inventario)

    assert (tmp_path / "modelo_cliente-1.pkl").exists()
    assert len(model.predict(inventario[["stock_actual", "ventas_ultimos_7_dias"]])) == 4


def test_model_repository_rechaza_identificador_invalido(tmp_path):
    repository = ModelRepository(tmp_path)

    try:
        repository.obtener_modelo_para_cliente("../otro", pd.DataFrame())
    except ValueError as exc:
        assert "identificador del cliente" in str(exc)
    else:
        raise AssertionError("Se esperaba ValueError para el identificador inválido")


def test_route_rechaza_pregunta_vacia(authenticated_client):
    response = authenticated_client.post(
        "/preguntar/cliente-1",
        json={"pregunta": ""},
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Falta el campo 'pregunta'."}


def test_route_usa_dependencias_inyectadas(tmp_path):
    class FakeInventoryService:
        COLUMNAS_INVENTARIO = InventoryService.COLUMNAS_INVENTARIO

        def generar_datos_cliente(self, cliente_id):
            return pd.DataFrame({
                "producto": ["Mouse"],
                "stock_actual": [3],
                "ventas_ultimos_7_dias": [5],
                "reabastecer": [True],
            })

        def obtener_informe_restock(
            self,
            df_cliente,
            model,
            recomendaciones=None,
        ):
            return "informe de prueba"

        def obtener_recomendaciones_restock(self, df_cliente, model):
            return [{
                "producto": "Mouse",
                "stock_actual": 3,
                "ventas_ultimos_7_dias": 5,
                "cantidad_reponer": 9,
            }]

    class FakeModelRepository:
        def validar_cliente_id(self, cliente_id):
            return None

        def obtener_modelo_para_cliente(self, cliente_id, df_cliente):
            return object()

        def obtener_modelo_para_usuario(self, user_id):
            return None

    class FakeResponder:
        def responder(self, pregunta, informe):
            assert pregunta == "¿Qué debo reponer?"
            assert informe == "informe de prueba"
            return "respuesta de prueba"

    app = create_app(
        inventory_service=FakeInventoryService(),
        model_repository=FakeModelRepository(),
        responder=FakeResponder(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )
    client = app.test_client()
    assert register_user(client).status_code == 201

    response = client.post(
        "/preguntar/cliente-1",
        json={"pregunta": "¿Qué debo reponer?"},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["respuesta"] == "respuesta de prueba"
    assert payload["consulta_id"]
    assert payload["modelo_personalizado"] is False
    assert payload["analisis_modelo"] == {
        "modelo": "regla_base",
        "productos_analizados": 1,
        "recomendaciones": [{
            "producto": "Mouse",
            "stock_actual": 3,
            "ventas_ultimos_7_dias": 5,
            "cantidad_reponer": 9,
        }],
    }
    assert len(client.get("/consultas").get_json()["consultas"]) == 1


def test_route_usa_inventario_enviado_por_el_frontend(tmp_path):
    class FakeInventoryService:
        COLUMNAS_INVENTARIO = InventoryService.COLUMNAS_INVENTARIO

        def generar_datos_cliente(self, cliente_id):
            raise AssertionError("No debería generar inventario ficticio.")

        def validar_inventario(self, records):
            assert records[0]["producto"] == "Mouse"
            return pd.DataFrame({
                "producto": ["Mouse"],
                "stock_actual": [3],
                "ventas_ultimos_7_dias": [5],
                "reabastecer": [True],
            })

        def obtener_informe_restock(
            self,
            df_cliente,
            model,
            recomendaciones=None,
        ):
            assert model is None
            return "informe desde inventario cargado"

        def obtener_recomendaciones_restock(self, df_cliente, model):
            assert model is None
            return [{
                "producto": "Mouse",
                "stock_actual": 3,
                "ventas_ultimos_7_dias": 5,
                "cantidad_reponer": 9,
            }]

    class FakeModelRepository:
        def validar_cliente_id(self, cliente_id):
            return None

        def obtener_modelo_para_usuario(self, user_id):
            return None

    class FakeResponder:
        def responder(self, pregunta, informe):
            assert informe == "informe desde inventario cargado"
            return "respuesta con datos cargados"

    app = create_app(
        inventory_service=FakeInventoryService(),
        model_repository=FakeModelRepository(),
        responder=FakeResponder(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )
    client = app.test_client()
    assert register_user(client).status_code == 201
    response = client.post(
        "/preguntar/cliente-1",
        json={
            "pregunta": "¿Qué debo reponer?",
            "inventario": [{
                "producto": "Mouse",
                "stock_actual": 3,
                "ventas_ultimos_7_dias": 5,
            }],
        },
    )

    assert response.status_code == 200
    assert response.get_json()["respuesta"] == "respuesta con datos cargados"


def test_route_rechaza_inventario_invalido(authenticated_client):
    response = authenticated_client.post(
        "/preguntar/cliente-1",
        json={
            "pregunta": "¿Qué debo reponer?",
            "inventario": [{
                "producto": "Mouse",
                "stock_actual": -1,
                "ventas_ultimos_7_dias": 5,
            }],
        },
    )

    assert response.status_code == 400
    assert "entero no negativo" in response.get_json()["error"]


def test_route_carga_y_valida_archivo_csv(authenticated_client):
    from io import BytesIO

    response = authenticated_client.post(
        "/inventario/validar",
        data={
            "archivo": (
                BytesIO(
                    b"producto,stock_actual,ventas_ultimos_7_dias\nMouse,3,5\n"
                ),
                "inventario.csv",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "cantidad": 1,
        "inventario": [{
            "producto": "Mouse",
            "stock_actual": 3,
            "ventas_ultimos_7_dias": 5,
        }],
    }


def test_login_guarda_password_hash_y_separa_historial(tmp_path):
    store = UserStore(tmp_path / "users.sqlite3")

    class FakeResponder:
        def responder(self, pregunta, informe):
            return f"Respuesta para {pregunta}"

    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        responder=FakeResponder(),
        user_store=store,
    )
    app.config["TESTING"] = True
    alice = app.test_client()
    registration = register_user(alice, "alice")
    assert registration.status_code == 201
    assert registration.get_json()["user"]["plan"] == "free"
    assert store.get_user_by_username("alice")["password_hash"] != "test-password"

    consultation = alice.post(
        "/preguntar/tienda-1",
        json={
            "pregunta": "¿Qué repongo?",
            "inventario": [{
                "producto": "Mouse",
                "stock_actual": 2,
                "ventas_ultimos_7_dias": 10,
            }],
        },
    )
    assert consultation.status_code == 200
    assert consultation.get_json()["consulta_id"]

    bob = app.test_client()
    assert register_user(bob, "bob").status_code == 201
    assert bob.get("/consultas").get_json() == {"consultas": []}
    assert len(alice.get("/consultas").get_json()["consultas"]) == 1


def test_decision_history_is_scoped_to_user_and_includes_feedback(tmp_path):
    class FakeResponder:
        def responder(self, pregunta, informe):
            return "Respuesta de prueba"

    user_store = UserStore(tmp_path / "users.sqlite3")
    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        responder=FakeResponder(),
        user_store=user_store,
    )
    app.config["TESTING"] = True
    alice = app.test_client()
    assert register_user(alice, "alice").status_code == 201
    alice_id = user_store.get_user_by_username("alice")["id"]
    user_store.set_user_plan(alice_id, "premium")
    consultation = alice.post(
        "/preguntar/tienda-1",
        json={
            "pregunta": "¿Repongo el Mouse?",
            "inventario": [
                {
                    "producto": "Mouse",
                    "stock_actual": 2,
                    "ventas_ultimos_7_dias": 10,
                },
                {
                    "producto": "Teclado",
                    "stock_actual": 20,
                    "ventas_ultimos_7_dias": 3,
                },
            ],
        },
    ).get_json()
    alice.post(
        f"/consultas/{consultation['consulta_id']}/feedback",
        json={
            "items": [
                {
                    "index": 0,
                    "should_restock": True,
                    "cantidad_reponer": 8,
                },
                {
                    "index": 1,
                    "should_restock": False,
                    "cantidad_reponer": 0,
                },
            ],
        },
    )

    response = alice.get("/decisiones").get_json()
    assert response["total"] == 2
    decisions = {item["producto"]: item for item in response["decisiones"]}
    assert decisions["Mouse"]["should_restock"] is True
    assert decisions["Mouse"]["cantidad_reponer"] == 8
    assert decisions["Mouse"]["question"] == "¿Repongo el Mouse?"
    assert decisions["Mouse"]["created_at"]
    assert decisions["Teclado"]["should_restock"] is False
    assert len(alice.get(
        "/decisiones?q=Mouse&decision=reponer"
    ).get_json()["decisiones"]) == 1
    assert len(alice.get(
        "/decisiones?decision=no_reponer"
    ).get_json()["decisiones"]) == 1

    bob = app.test_client()
    assert register_user(bob, "bob").status_code == 201
    assert bob.get("/decisiones").get_json() == {
        "decisiones": [],
        "total": 0,
    }


def test_feedback_entrena_modelo_independiente_del_usuario(tmp_path):
    class FakeResponder:
        def responder(self, pregunta, informe):
            return "Respuesta de prueba"

    model_repository = ModelRepository(tmp_path / "models")
    app = create_app(
        model_repository=model_repository,
        responder=FakeResponder(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )
    app.config["TESTING"] = True
    client = app.test_client()
    assert register_user(client, "alice").status_code == 201
    initial_user = client.get("/auth/me").get_json()["user"]
    assert initial_user["model_trained"] is False
    assert initial_user["quantity_model_trained"] is False

    for index in range(model_repository.MIN_FEEDBACK_FOR_TRAINING):
        consultation = client.post(
            "/preguntar/tienda-1",
            json={
                "pregunta": "¿Repongo este producto?",
                "inventario": [{
                    "producto": f"Producto {index}",
                    "stock_actual": index + 1,
                    "ventas_ultimos_7_dias": 30 - index,
                }],
            },
        ).get_json()
        should_restock = index % 2 == 0
        feedback = client.post(
            f"/consultas/{consultation['consulta_id']}/feedback",
            json={
                "items": [{
                    "index": 0,
                    "should_restock": should_restock,
                    "cantidad_reponer": 5 if should_restock else 0,
                }],
            },
        )

    assert feedback.status_code == 200
    assert feedback.get_json() == {
        "feedback_count": model_repository.MIN_FEEDBACK_FOR_TRAINING,
        "model_trained": True,
        "quantity_model_trained": True,
        "training_threshold": model_repository.MIN_FEEDBACK_FOR_TRAINING,
    }

    user_id = client.get("/auth/me").get_json()["user"]["id"]
    trained_user = client.get("/auth/me").get_json()["user"]
    assert trained_user["model_trained"] is True
    assert trained_user["quantity_model_trained"] is True
    personal_model = model_repository.obtener_modelo_para_usuario(user_id)
    assert personal_model is not None

    inventory = InventoryService().validar_inventario([{
        "producto": "Producto 0",
        "stock_actual": 1,
        "ventas_ultimos_7_dias": 30,
    }])
    report = InventoryService().obtener_informe_restock(
        inventory,
        personal_model,
    )
    assert "Producto 0: pedir 5 unidades" in report


def test_configura_cookies_para_frontend_en_sitio_distinto(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("SESSION_COOKIE_SAMESITE", "None")
    monkeypatch.setenv("SESSION_COOKIE_SECURE", "true")
    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        responder=object(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )

    assert app.config["SESSION_COOKIE_SAMESITE"] == "None"
    assert app.config["SESSION_COOKIE_SECURE"] is True


def test_cors_permite_alias_localhost_del_frontend(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "FRONTEND_ORIGIN",
        "http://127.0.0.1:5173, http://localhost:5173",
    )
    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        responder=object(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )

    response = app.test_client().get(
        "/health",
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.headers["Access-Control-Allow-Origin"] == (
        "http://localhost:5173"
    )
    assert response.headers["Access-Control-Allow-Credentials"] == "true"


def test_seed_demo_entrena_perfiles_independientes(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MODE", "true")
    user_store = UserStore(tmp_path / "users.sqlite3")
    model_repository = ModelRepository(tmp_path / "models")
    app = create_app(
        model_repository=model_repository,
        responder=object(),
        user_store=user_store,
    )
    client = app.test_client()

    response = client.post("/demo/seed")
    accounts = response.get_json()["accounts"]
    assert response.status_code == 200
    assert len(accounts) == len(DEMO_PROFILES)
    assert all(account["status"] == "created" for account in accounts)
    assert all(account["feedback_count"] == 400 for account in accounts)
    assert all(account["quantity_model_trained"] for account in accounts)
    assert {
        account["username"]: account["plan"] for account in accounts
    } == {
        "demo_anticipado": "premium",
        "demo_equilibrado": "free",
        "demo_conservador": "free",
    }

    inventory = InventoryService().validar_inventario([{
        "producto": "Producto demo 01",
        "stock_actual": 15,
        "ventas_ultimos_7_dias": 20,
    }])
    predictions = {}
    for profile in DEMO_PROFILES:
        user = user_store.get_user_by_username(profile["username"])
        model = model_repository.obtener_modelo_para_usuario(user["id"])
        features = inventory[
            ["producto", "stock_actual", "ventas_ultimos_7_dias"]
        ]
        predictions[profile["username"]] = bool(
            model["restock"].predict(features)[0]
        )

    assert predictions["demo_anticipado"] is True
    assert predictions["demo_equilibrado"] is True
    assert predictions["demo_conservador"] is False
    assert all(
        client.post("/auth/login", json={
            "username": profile["username"],
            "password": "demo1234",
        }).status_code == 200
        for profile in DEMO_PROFILES
    )
    assert client.post("/auth/login", json={
        "username": "demo_anticipado",
        "password": "demo1234",
    }).status_code == 200
    demo_history = client.get("/decisiones").get_json()
    demo_decisions = demo_history["decisiones"]
    assert len(demo_decisions) == 50
    assert demo_history["total"] == 400
    assert demo_decisions[0]["question"].startswith("Datos sintéticos")
    assert demo_decisions[0]["created_at"]
    next_page = client.get("/decisiones?offset=50").get_json()["decisiones"]
    assert len(next_page) == 50
    assert not {
        decision["id"] for decision in demo_decisions
    }.intersection(decision["id"] for decision in next_page)
    assert client.post("/auth/login", json={
        "username": "demo_equilibrado",
        "password": "demo1234",
    }).status_code == 200
    free_history = client.get("/decisiones").get_json()
    assert len(free_history["decisiones"]) == 20
    assert free_history["total"] == 400
    assert client.get("/decisiones?q=Producto").status_code == 403
    assert client.get("/decisiones?offset=20").status_code == 403
    skipped_accounts = client.post("/demo/seed").get_json()["accounts"]
    assert all(account["status"] == "skipped" for account in skipped_accounts)
    assert {
        account["username"]: account["plan"] for account in skipped_accounts
    } == {
        "demo_anticipado": "premium",
        "demo_equilibrado": "free",
        "demo_conservador": "free",
    }


def test_seed_demo_endpoint_desactivado_por_defecto(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MODE", "false")
    app = create_app(
        model_repository=ModelRepository(tmp_path / "models"),
        responder=object(),
        user_store=UserStore(tmp_path / "users.sqlite3"),
    )

    response = app.test_client().post("/demo/seed")

    assert response.status_code == 404
    assert response.get_json() == {
        "error": "La generación de demo está desactivada.",
    }
