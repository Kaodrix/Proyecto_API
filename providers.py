import asyncio
import os
import time
from abc import ABC, abstractmethod
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI

load_dotenv()

import re

PLAIN_TEXT_INSTRUCTION = (
    "Responde únicamente en texto plano estándar. "
    "No uses notación LaTeX (como \\(...\\), \\[...\\], \\mathbf, \\,) ni formato Markdown "
    "(sin asteriscos, encabezados ni bloques de código). "
    "Escribe fórmulas y números de forma simple y legible (ejemplo: n^2 = 10000, O(n^2))."
)


def clean_plain_text(text: str) -> str:
    if not text:
        return ""
    s = text
    # Quitar comandos LaTeX comunes conservando su contenido
    s = re.sub(r"\\(?:mathbf|mathrm|text|textit|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\,", " ").replace(r"\times", "x").replace(r"\cdot", "*")
    s = re.sub(r"\\[\(\)\[\]]", "", s)
    # Quitar negritas/cursivas/encabezados Markdown
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"(?m)^#{1,6}\s+", "", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()

async def retry_on_rate_limit(coro_factory, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as e:
            msg = str(e)
            is_rate_limit = "429" in msg or "rate limit" in msg.lower() or "RESOURCE_EXHAUSTED" in msg
            if not is_rate_limit or attempt == max_retries - 1:
                raise
            match = re.search(r"try again in ([\d.]+)s", msg, re.IGNORECASE)
            wait_sec = (float(match.group(1)) + 0.5) if match else (6.0 * (attempt + 1))
            await asyncio.sleep(wait_sec)


class AIProvider(ABC):
    name: str

    @abstractmethod
    async def ask(self, question: str, temperature: float = 0.0) -> dict:
        pass


class GeminiProvider(AIProvider):
    def __init__(self, model: str = "gemini-helium"):
        self.name = f"gemini:{model}"
        self.model = model
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    async def ask(self, question: str, temperature: float = 0.0) -> dict:
        start = time.perf_counter()
        try:
            response = await retry_on_rate_limit(
                lambda: asyncio.to_thread(
                    self.client.models.generate_content,
                    model=self.model,
                    contents=question,
                    config=types.GenerateContentConfig(temperature=temperature),
                )
            )
            return {
                "provider": self.name,
                "answer": response.text or "",
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "error": None,
            }
        except Exception as e:
            return {
                "provider": self.name,
                "answer": "",
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "error": str(e),
            }


class OpenAICompatibleProvider(AIProvider):
    def __init__(
        self,
        model: str,
        api_key: str,
        prefix: str = "openai",
        base_url: str | None = None,
        supports_temperature: bool = True,
    ):
        self.name = f"{prefix}:{model}"
        self.model = model
        self.supports_temperature = supports_temperature
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def ask(self, question: str, temperature: float = 0.0) -> dict:
        start = time.perf_counter()
        try:
            params = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": PLAIN_TEXT_INSTRUCTION},
                    {"role": "user", "content": question},
                ],
            }
            
            if self.supports_temperature:
                params["temperature"] = temperature

            response = await retry_on_rate_limit(
                lambda: self.client.chat.completions.create(**params)
            )

            answer = response.choices[0].message.content or ""
            return {
                "provider": self.name,
                "answer": answer,
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "error": None,
            }
        except Exception as e:
            return {
                "provider": self.name,
                "answer": "",
                "latency_ms": round((time.perf_counter() - start) * 1000),
                "error": str(e),
            }

# Registro dinámico: solo activa los proveedores cuya clave esté en .env
PROVIDERS: dict[str, AIProvider] = {}

if os.getenv("GEMINI_API_KEY"):
    PROVIDERS["gemini-basico"] = GeminiProvider("gemini-3.5-flash-lite")

if os.getenv("OPENAI_API_KEY"):
    PROVIDERS["openai-basico"] = OpenAICompatibleProvider(
        model="gpt-6-luna",
        api_key=os.getenv("OPENAI_API_KEY"),
        prefix="openai",
        supports_temperature=False,
    )

# Listos para cuando agregues sus claves al .env:
if os.getenv("DEEPSEEK_API_KEY"):
    PROVIDERS["deepseek-basico"] = OpenAICompatibleProvider(
        model="deepseek-flash",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        prefix="deepseek",
        base_url="https://api.deepseek.com",
    )

if os.getenv("XAI_API_KEY"):
    PROVIDERS["grok-basico"] = OpenAICompatibleProvider(
        model="grok-4-1-fast",
        api_key=os.getenv("XAI_API_KEY"),
        prefix="grok",
        base_url="https://api.x.ai/v1",
    )

if os.getenv("GROQ_API_KEY"):
    PROVIDERS["meta-basico"] = OpenAICompatibleProvider(
        model=os.getenv("META_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
        api_key=os.getenv("GROQ_API_KEY"),
        prefix="meta",
        base_url="https://api.groq.com/openai/v1",
    )