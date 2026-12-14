import os

from dotenv import load_dotenv

load_dotenv()


class GeminiResponder:
    def __init__(self, api_key=None):
        self.api_key = api_key

    def responder(self, pregunta_usuario, info_restock):
        api_key = self.api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "La variable de entorno GEMINI_API_KEY no está configurada."
            )

        import google.generativeai as genai

        genai.configure(api_key=api_key)
        system_prompt = (
            "Sos un experto en gestión de stock y reabastecimiento. "
            "Respondé de forma formal y precisa. "
            "Utilizá los siguientes datos de inventario:\n\n"
        )
        model = genai.GenerativeModel(model_name="gemini-3.5-flash-lite")
        response = model.generate_content(
            f"{pregunta_usuario}\n\n{system_prompt}{info_restock}"
        )
        if not response.text:
            raise RuntimeError("Gemini devolvió una respuesta vacía.")
        return response.text
