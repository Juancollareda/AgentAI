from stock_ai.app import create_app
from stock_ai.gemini_responder import GeminiResponder
from stock_ai.inventory import InventoryService
from stock_ai.model_repository import ModelRepository


_inventory_service = InventoryService()
_model_repository = ModelRepository()


def generar_datos_cliente(cliente_id):
    return _inventory_service.generar_datos_cliente(cliente_id)


def obtener_modelo_para_cliente(cliente_id, df_cliente):
    return _model_repository.obtener_modelo_para_cliente(cliente_id, df_cliente)


def responder_con_gemini(pregunta_usuario, info_restock):
    return GeminiResponder().responder(pregunta_usuario, info_restock)


def calcular_cantidad_a_pedir(stock, ventas):
    return _inventory_service.calcular_cantidad_a_pedir(stock, ventas)


def obtener_informe_restock(df_cliente, model):
    return _inventory_service.obtener_informe_restock(df_cliente, model)


app = create_app(
    inventory_service=_inventory_service,
    model_repository=_model_repository,
    responder=GeminiResponder(),
)


if __name__ == "__main__":
    app.run(debug=True)
