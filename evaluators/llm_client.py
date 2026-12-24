import asyncio
import json
import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI
from typer import prompt

load_dotenv()

MAX_JUDGE_TOKENS = int(os.getenv("MAX_JUDGE_TOKENS", "420"))

# Registro de jueces disponibles según claves en .env (prioriza modelos rápidos y económicos)
JUDGE_CONFIGS = {
    "gemini": {
        "env_key": "GEMINI_API_KEY",
        "label": "Gemini",
        "default_model": os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite"),
        "fallback_model": "gemini-helium",
        "base_url": None,
        "supports_temperature": True,
    },
    "openai": {
        "env_key": "OPENAI_API_KEY",
        "label": "OpenAI",
        "default_model": os.getenv("OPENAI_JUDGE_MODEL", "gpt-6.2-sol"),
        "base_url": None,
        "supports_temperature": False,
    },
    "deepseek": {
        "env_key": "DEEPSEEK_API_KEY",
        "label": "DeepSeek",
        "default_model": os.getenv("DEEPSEEK_JUDGE_MODEL", "deepseek-flash"),
        "base_url": "https://api.deepseek.com",
        "supports_temperature": True,
    },
    "grok": {
        "env_key": "XAI_API_KEY",
        "label": "Grok (xAI)",
        "default_model": os.getenv("GROK_JUDGE_MODEL", "grok-4-1-fast"),
        "base_url": "https://api.x.ai/v1",
        "supports_temperature": True,
    },
    "meta": {
        "env_key": "GROQ_API_KEY",
        "label": "Meta (Groq)",
        "default_model": os.getenv("META_JUDGE_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
        "base_url": "https://api.groq.com/openai/v1",
        "supports_temperature": True,
    },
}


def get_available_judges() -> list[dict]:
    available = []
    for key, cfg in JUDGE_CONFIGS.items():
        if os.getenv(cfg["env_key"]):
            available.append({
                "key": key,
                "label": f"{cfg['label']} ({cfg['default_model']})",
                "model": cfg["default_model"],
            })
    return available


def get_judge_model_name(judge_provider: str) -> str:
    cfg = JUDGE_CONFIGS.get(judge_provider)
    return cfg["default_model"] if cfg else judge_provider


def resolve_two_judges(
    evaluated_provider: str,
    judge_1: str = "auto",
    judge_2: str = "auto",
) -> tuple[str, str]:
    """Devuelve exactamente 2 jueces distintos configurados en .env.
    En modo 'auto', prioriza jueces de familias distintas a la IA evaluada (reduce sesgo).
    """
    available = [j["key"] for j in get_available_judges()]
    if len(available) < 2:
        raise ValueError(
            "Se requieren al menos 2 proveedores con API key en .env para ejecutar 2 jueces distintos "
            f"(actualmente disponibles: {available or 'ninguno'})."
        )

    prov = (evaluated_provider or "").lower()
    # Orden preferido: primero los que NO coinciden con la familia evaluada
    external = [k for k in available if not prov.startswith(k)]
    same = [k for k in available if prov.startswith(k)]
    preferred_order = external + same

    chosen: list[str] = []
    for req in (judge_1, judge_2):
        if req in available and req not in chosen:
            chosen.append(req)

    for candidate in preferred_order:
        if len(chosen) >= 2:
            break
        if candidate not in chosen:
            chosen.append(candidate)

    return chosen[0], chosen[1]


def _extract_json(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("El juez devolvió una respuesta vacía.")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


async def _retry_transient(coro_factory, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as e:
            msg = str(e)
            is_transient = any(
                k in msg.lower()
                for k in (
                    "429", "503", "500", "unavailable", "rate limit",
                    "high demand", "overloaded", "resource_exhausted",
                )
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            match = re.search(r"try again in ([\d.]+)s", msg, re.IGNORECASE)
            wait_sec = (float(match.group(1)) + 0.5) if match else (3.0 * (2 ** attempt))
            await asyncio.sleep(wait_sec)

async def _call_deepseek_json(prompt: str, max_retries: int = 3) -> dict:
    client = AsyncOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )
    model = os.getenv("DEEPSEEK_JUDGE_MODEL", "deepseek-flash")
    max_tokens = 2048
    last_err = None

    for attempt in range(max_retries):
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Responde únicamente con un objeto JSON válido, completo y sin texto adicional.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"},
        )
        choice = resp.choices[0]
        raw = (choice.message.content or "").strip()

        if not raw:
            last_err = ValueError("El juez devolvió una respuesta vacía.")
            await asyncio.sleep(1.0 * (attempt + 1))
            continue

        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            last_err = e
            if choice.finish_reason == "length":
                max_tokens = min(max_tokens * 2, 8192)
            await asyncio.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Error en juez deepseek tras {max_retries} intentos: {last_err}")

async def call_judge_json(
    prompt: str,
    judge_provider: str,
    max_output_tokens: int = MAX_JUDGE_TOKENS,
) -> tuple[dict, dict]:
    """Invoca al juez configurado y retorna (json_dict, usage_dict)."""
    cfg = JUDGE_CONFIGS.get(judge_provider)
    if not cfg:
        raise ValueError(f"Juez no soportado: {judge_provider}")
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise ValueError(f"Falta la variable de entorno {cfg['env_key']} para el juez '{judge_provider}'.")

    if judge_provider == "gemini":
        client = genai.Client(api_key=api_key)
        primary = cfg["default_model"]
        fallback = cfg.get("fallback_model")
        models_to_try = [primary] + ([fallback] if fallback and fallback != primary else [])

        for idx, model_name in enumerate(models_to_try):
            try:
                resp = await _retry_transient(
                    lambda m=model_name: asyncio.to_thread(
                        client.models.generate_content,
                        model=m,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            max_output_tokens=max_output_tokens,
                            response_mime_type="application/json",
                        ),
                    )
                )
                usage = getattr(resp, "usage_metadata", None)
                meta = {
                    "model": model_name,
                    "tokens_in": int(getattr(usage, "prompt_token_count", 0) or 0),
                    "tokens_out": int(getattr(usage, "candidates_token_count", 0) or 0),
                }
                return _extract_json(resp.text), meta
            except Exception as e:
                is_last = idx == len(models_to_try) - 1
                if is_last or ("503" not in str(e) and "UNAVAILABLE" not in str(e)):
                    raise

    if judge_provider == "deepseek":
        return await _call_deepseek_json(prompt)
    
    client = AsyncOpenAI(api_key=api_key, base_url=cfg["base_url"])
    model_name = cfg["default_model"]
    params = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Eres un evaluador científico estricto. Responde SOLO JSON válido y conciso."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if cfg.get("supports_temperature", True):
        params["temperature"] = 0.0
        params["max_tokens"] = max_output_tokens
    else:
        params["max_completion_tokens"] = max_output_tokens

    resp = await _retry_transient(lambda: client.chat.completions.create(**params))
    usage = getattr(resp, "usage", None)
    meta = {
        "model": model_name,
        "tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0),
        "tokens_out": int(getattr(usage, "completion_tokens", 0) or 0),
    }
    return _extract_json(resp.choices[0].message.content), meta