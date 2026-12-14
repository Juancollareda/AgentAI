import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from stock_ai.gemini_responder import GeminiResponder


def test_responder_uses_environment_key_and_returns_response(monkeypatch):
    configured_keys = []
    generated_prompts = []

    class FakeModel:
        def generate_content(self, prompt):
            generated_prompts.append(prompt)
            return SimpleNamespace(text="respuesta de prueba")

    fake_genai = SimpleNamespace(
        configure=lambda api_key: configured_keys.append(api_key),
        GenerativeModel=lambda model_name: FakeModel(),
    )
    fake_google = ModuleType("google")
    fake_google.__path__ = []
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.generativeai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "clave-de-prueba")

    response = GeminiResponder().responder("Pregunta", "Inventario")

    assert response == "respuesta de prueba"
    assert configured_keys == ["clave-de-prueba"]
    assert "Pregunta" in generated_prompts[0]
    assert "Inventario" in generated_prompts[0]


def test_responder_reports_missing_environment_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiResponder().responder("Pregunta", "Inventario")


@pytest.mark.skipif(
    os.getenv("GEMINI_LIVE_TEST") != "1",
    reason="Activa GEMINI_LIVE_TEST=1 para llamar a la API real.",
)
def test_gemini_live_connection():
    response = GeminiResponder().responder(
        "Responde solamente: conexión correcta.",
        "Prueba de conexión; no hay datos reales de inventario.",
    )

    assert response.strip()
