import os

from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

from stock_ai.model_repository import ModelRepository
from stock_ai.user_store import UserStore


DEMO_PROFILES = (
    {
        "username": "demo_anticipado",
        "password": "demo1234",
        "name": "Anticipado",
        "plan": "premium",
        "restock_coverage": 1.5,
        "target_coverage": 2.8,
    },
    {
        "username": "demo_equilibrado",
        "password": "demo1234",
        "name": "Equilibrado",
        "plan": "free",
        "restock_coverage": 1.0,
        "target_coverage": 2.0,
    },
    {
        "username": "demo_conservador",
        "password": "demo1234",
        "name": "Conservador",
        "plan": "free",
        "restock_coverage": 0.5,
        "target_coverage": 1.25,
    },
)

SALES_VALUES = (20, 40, 60, 80, 100)
STOCK_COVERAGE_VALUES = (
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
)


def _synthetic_examples(profile):
    inventory = []
    feedback = []
    for product_number in range(1, 11):
        product = f"Producto demo {product_number:02d}"
        for sales in SALES_VALUES:
            for coverage in STOCK_COVERAGE_VALUES:
                stock = int(sales * coverage)
                should_restock = coverage <= profile["restock_coverage"]
                inventory.append({
                    "producto": product,
                    "stock_actual": stock,
                    "ventas_ultimos_7_dias": sales,
                })
                feedback.append({
                    "index": len(inventory) - 1,
                    "should_restock": should_restock,
                    "cantidad_reponer": (
                        max(1, round(sales * profile["target_coverage"]) - stock)
                        if should_restock
                        else 0
                    ),
                })
    return inventory, feedback


def seed_demo_users(user_store, model_repository):
    results = []
    for profile in DEMO_PROFILES:
        user = user_store.get_user_by_username(profile["username"])
        if user is not None:
            if not check_password_hash(
                user["password_hash"],
                profile["password"],
            ):
                results.append({
                    "username": profile["username"],
                    "status": "conflict",
                })
                continue
            user_store.set_user_plan(user["id"], profile["plan"])
            existing_model = model_repository.obtener_modelo_para_usuario(
                user["id"]
            )
            if existing_model is not None:
                results.append({
                    "username": profile["username"],
                    "password": profile["password"],
                    "plan": profile["plan"],
                    "status": "skipped",
                    "feedback_count": user_store.get_feedback_count(user["id"]),
                    "model_trained": True,
                    "quantity_model_trained": (
                        existing_model.get("quantity") is not None
                        if isinstance(existing_model, dict)
                        else False
                    ),
                })
                continue
        else:
            user = user_store.create_user(
                profile["username"],
                generate_password_hash(profile["password"]),
                plan=profile["plan"],
            )
        inventory, feedback = _synthetic_examples(profile)
        consultation_id = user_store.save_consultation(
            user["id"],
            f"demo-{profile['username']}",
            "Datos sintéticos de demostración: historial de decisiones del perfil.",
            (
                f"Perfil {profile['name']}: se simularon decisiones de reposición "
                "para entrenar el modelo personal."
            ),
            inventory,
        )
        feedback_count = user_store.save_feedback(
            user["id"],
            consultation_id,
            feedback,
        )
        training = model_repository.entrenar_modelo_para_usuario(
            user["id"],
            user_store.get_training_feedback(user["id"]),
        )
        if not training["trained"]:
            raise RuntimeError(
                f"No se pudo entrenar el perfil de demostración "
                f"{profile['username']}."
            )
        results.append({
            "username": profile["username"],
            "password": profile["password"],
            "plan": profile["plan"],
            "status": "created",
            "feedback_count": feedback_count,
            "model_trained": training["trained"],
            "quantity_model_trained": training["quantity_model_trained"],
        })
    return results


def main():
    load_dotenv()
    if os.getenv("DEMO_MODE", "false").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        raise SystemExit(
            "La carga de perfiles está desactivada. Activa DEMO_MODE=true "
            "solo en el entorno local de demostración."
        )

    user_store = UserStore(
        os.getenv("STOCKAI_DATABASE_PATH", "data/agentai.sqlite3")
    )
    model_repository = ModelRepository()
    for result in seed_demo_users(user_store, model_repository):
        if result["status"] == "conflict":
            print(
                f"{result['username']}: ya existe con otra contraseña; "
                "se omitió sin modificar la cuenta."
            )
            continue
        action = "Ya estaba creado" if result["status"] == "skipped" else "Creado"
        print(
            f"{action} {result['username']} / {result['password']} "
            f"({result['plan']}) - "
            f"{result['feedback_count']} decisiones; "
            f"modelo de reposición y cantidades entrenados."
        )


if __name__ == "__main__":
    main()
