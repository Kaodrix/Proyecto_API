"""Conectores unificados para los 5 asistentes de IA evaluados en modo libro cerrado.

Cada proveedor envía exactamente la misma instrucción de texto plano (sin búsqueda web
ni historial previo), reintenta automáticamente ante límites de tasa y guarda cada
respuesta en la caché SQLite local.
"""
import asyncio
import os
import re
import time
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI

from evaluators.cache import get_cached, make_cache_key, set_cached

load_dotenv()

MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "500"))

# Instrucción en español compartida por los 5 modelos para mantener respuestas comparables
PLAIN_TEXT_INSTRUCTION = (
    "Responde de forma precisa, concisa y únicamente en texto plano estándar. "
    "No uses LaTeX (\\(...\\), \\[...\\], \\mathbf) ni Markdown (sin asteriscos, encabezados ni bloques de código). "
    "Escribe fórmulas y números de forma simple (ej.: n^2 = 10000, O(n^2)) e incluye siempre las unidades físicas en respuestas numéricas (ej.: 22.5 kN·m)."
)


def clean_plain_text(text: str) -> str:
    """Limpia restos de LaTeX o Markdown por si algún modelo ignora la instrucción de formato."""
    if not text:
        return ""
    cleaned = text
    cleaned = re.sub(r"\\(?:mathbf|mathrm|text|textit|textbf)\{([^}]*)\}", r"\1", cleaned)
    cleaned = cleaned.replace(r"\,", " ").replace(r"\times", "x").replace(r"\cdot", "*")
    cleaned = re.sub(r"\\[\(\)\[\]]", "", cleaned)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^#{1,6}\s+", "", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


async def retry_on_rate_limit(coro_factory, max_retries: int = 5):
    """Reintenta la llamada si el proveedor responde con 429, 503 o saturación temporal."""
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = (
                "429" in msg
                or "rate limit" in msg.lower()
                or "resource_exhausted" in msg.lower()
                or "503" in msg
            )
            if not is_rate_limit or attempt == max_retries - 1:
                raise
            match = re.search(r"try again in ([\d.]+)s", msg, re.IGNORECASE)
            wait_sec = (float(match.group(1)) + 0.5) if match else (5.0 * (attempt + 1))
            await asyncio.sleep(wait_sec)


class AIProvider(ABC):
    """Interfaz base que deben implementar todos los conectores de IA."""

    name: str
    model: str

    @abstractmethod
    async def ask(self, question: str, temperature: float = 0.0, use_cache: bool = True) -> dict:
        pass


class GeminiProvider(AIProvider):
    """Conector oficial para modelos Gemini usando el SDK google-genai."""

    def __init__(self, model: str = "gemini-3.5-flash-lite"):
        self.name = f"gemini:{model}"
        self.model = model
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    async def ask(self, question: str, temperature: float = 0.0, use_cache: bool = True) -> dict:
        cache_key = make_cache_key("v3", self.name, question.strip(), temperature, MAX_ANSWER_TOKENS)
        if use_cache:
            cached = get_cached("ai_cache", cache_key)
            if cached:
                return {**cached, "from_cache": True, "latency_ms": 0}

        start = time.perf_counter()
        try:
            response = await retry_on_rate_limit(
                lambda: asyncio.to_thread(
                    self.client.models.generate_content,
                    model=self.model,
                    contents=question,
                    config=types.GenerateContentConfig(
                        system_instruction=PLAIN_TEXT_INSTRUCTION,
                        temperature=temperature,
                        max_output_tokens=MAX_ANSWER_TOKENS,
                    ),
                )
            )
            usage = getattr(response, "usage_metadata", None)
            tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
            tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0)
            answer = clean_plain_text(response.text or "")
            result = {
                "provider": self.name,
                "answer": answer,
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "from_cache": False,
                "error": None,
            }
            if use_cache and answer:
                set_cached("ai_cache", cache_key, result)
            return result
        except Exception as exc:
            return {
                "provider": self.name,
                "answer": "",
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "tokens_in": 0,
                "tokens_out": 0,
                "from_cache": False,
                "error": str(exc),
            }


class OpenAICompatibleProvider(AIProvider):
    """Conector genérico para APIs compatibles con OpenAI (OpenAI, DeepSeek, Grok y Meta AI)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        prefix: str = "openai",
        base_url: str | None = None,
        supports_temperature: bool = True,
        use_max_completion_tokens: bool = False,
        reasoning_effort: str | None = None,
        extra_body: dict | None = None,
    ):
        self.name = f"{prefix}:{model}"
        self.model = model
        self.supports_temperature = supports_temperature
        self.use_max_completion_tokens = use_max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def ask(self, question: str, temperature: float = 0.0, use_cache: bool = True) -> dict:
        cache_key = make_cache_key("v3", self.name, question.strip(), temperature, MAX_ANSWER_TOKENS)
        if use_cache:
            cached = get_cached("ai_cache", cache_key)
            if cached:
                return {**cached, "from_cache": True, "latency_ms": 0}

        start = time.perf_counter()
        try:
            params = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": PLAIN_TEXT_INSTRUCTION},
                    {"role": "user", "content": question},
                ],
            }
            if self.reasoning_effort is not None:
                params["reasoning_effort"] = self.reasoning_effort
            if self.supports_temperature:
                params["temperature"] = temperature
            if self.use_max_completion_tokens:
                params["max_completion_tokens"] = MAX_ANSWER_TOKENS
            else:
                params["max_tokens"] = MAX_ANSWER_TOKENS
            if self.extra_body:
                params["extra_body"] = self.extra_body

            response = await retry_on_rate_limit(
                lambda: self.client.chat.completions.create(**params)
            )
            usage = getattr(response, "usage", None)
            tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
            answer = clean_plain_text(response.choices[0].message.content or "")
            result = {
                "provider": self.name,
                "answer": answer,
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "from_cache": False,
                "error": None,
            }
            if use_cache and answer:
                set_cached("ai_cache", cache_key, result)
            return result
        except Exception as exc:
            return {
                "provider": self.name,
                "answer": "",
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "tokens_in": 0,
                "tokens_out": 0,
                "from_cache": False,
                "error": str(exc),
            }


# Registro dinámico: cada modelo solo se activa si encuentra su API key en .env
PROVIDERS: dict[str, AIProvider] = {}

if os.getenv("GEMINI_API_KEY"):
    PROVIDERS["gemini-basic"] = GeminiProvider(
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    )

if os.getenv("OPENAI_API_KEY"):
    PROVIDERS["openai-basic"] = OpenAICompatibleProvider(
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        api_key=os.getenv("OPENAI_API_KEY"),
        prefix="openai",
        supports_temperature=True,
        use_max_completion_tokens=True,
        reasoning_effort="none",
    )

if os.getenv("DEEPSEEK_API_KEY"):
    PROVIDERS["deepseek-basic"] = OpenAICompatibleProvider(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        prefix="deepseek",
        base_url="https://api.deepseek.com",
        extra_body={"reasoning_effort": "none"},
    )

if os.getenv("XAI_API_KEY"):
    PROVIDERS["grok-basic"] = OpenAICompatibleProvider(
        model=os.getenv("GROK_MODEL", "grok-4.3"),
        api_key=os.getenv("XAI_API_KEY"),
        prefix="grok",
        base_url="https://api.x.ai/v1",
        extra_body={"reasoning_effort": "none"},
    )

meta_key = os.getenv("META_API_KEY") or os.getenv("LLAMA_API_KEY")
if meta_key:
    PROVIDERS["meta-basic"] = OpenAICompatibleProvider(
        model=os.getenv("META_MODEL", "muse-spark-1.3"),
        api_key=meta_key,
        prefix="meta",
        base_url="https://api.meta.ai/v1",
        use_max_completion_tokens=True,
        reasoning_effort="minimal",
    )
