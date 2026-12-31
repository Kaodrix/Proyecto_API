"""Cliente del panel de jueces externos independientes.

Mantiene separados a los jueces de las 5 IAs evaluadas para evitar sesgo de auto-preferencia:
- Juez 1 (primario): Mistral AI
- Juez 2 (primario): Qwen (Alibaba Model Studio)
- Desempatador (árbitro): Claude (Anthropic), invocado solo cuando hay desacuerdo.
"""
import asyncio
import json
import os
import re
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

MAX_JUDGE_TOKENS = int(os.getenv("MAX_JUDGE_TOKENS", "800"))

JUDGE_CONFIGS = {
    "mistral": {
        "env_key": "MISTRAL_API_KEY",
        "label": "Mistral AI",
        "default_model": os.getenv("MISTRAL_JUDGE_MODEL", "mistral-small-latest"),
        "base_url": "https://api.mistral.ai/v1",
        "reasoning_effort": "none",
    },
    "qwen": {
        "env_key": "DASHSCOPE_API_KEY",
        "label": "Qwen (Alibaba)",
        "default_model": os.getenv("QWEN_JUDGE_MODEL", "qwen3.7-plus"),
        "base_url": os.getenv(
            "QWEN_BASE_URL",
            "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
        ),
        "extra_body": {"enable_thinking": False},
    },
    "claude": {
        "env_key": "ANTHROPIC_API_KEY",
        "label": "Claude (Anthropic)",
        "default_model": os.getenv("CLAUDE_JUDGE_MODEL", "claude-sonnet-5-6"),
        "base_url": None,
    },
}


def get_available_judges() -> list[dict]:
    """Lista únicamente los jueces que tienen su API key configurada en el entorno."""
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
    """Devuelve el nombre exacto del modelo configurado para un proveedor juez."""
    cfg = JUDGE_CONFIGS.get(judge_provider)
    return cfg["default_model"] if cfg else judge_provider


def resolve_judge_panel(
    judge_1: str = "mistral",
    judge_2: str = "qwen",
    tiebreaker_judge: str = "claude",
) -> tuple[str, str, str | None]:
    """Resuelve la terna (juez 1, juez 2, desempatador) verificando las claves en .env."""
    available = [j["key"] for j in get_available_judges()]
    if len(available) < 2:
        raise ValueError(
            "Se requieren al menos 2 jueces externos con API key en .env "
            "(MISTRAL_API_KEY, DASHSCOPE_API_KEY, ANTHROPIC_API_KEY). "
            f"Detectados: {available or 'ninguno'}."
        )

    preferred = ["mistral", "qwen", "claude"]
    chosen: list[str] = []
    for requested in (judge_1, judge_2):
        if requested != "auto" and requested in available and requested not in chosen:
            chosen.append(requested)
    for candidate in preferred:
        if len(chosen) >= 2:
            break
        if candidate in available and candidate not in chosen:
            chosen.append(candidate)

    tiebreaker: str | None = None
    if tiebreaker_judge and tiebreaker_judge != "none":
        if tiebreaker_judge == "auto":
            remaining = [k for k in preferred if k in available and k not in chosen]
            tiebreaker = remaining[0] if remaining else None
        elif tiebreaker_judge in available and tiebreaker_judge not in chosen:
            tiebreaker = tiebreaker_judge

    return chosen[0], chosen[1], tiebreaker


def _extract_content_text(content) -> str:
    """Extrae el texto útil ya sea que la API devuelva un string o una lista de bloques."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in (None, "text") and block.get("text"):
                    parts.append(str(block["text"]))
            else:
                if getattr(block, "type", None) in (None, "text") and getattr(block, "text", None):
                    parts.append(str(block.text))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _extract_json(raw_text: str) -> dict:
    """Parsea el JSON del juez, recortando texto sobrante si el modelo agregó envoltura."""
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
    """Reintenta llamadas con espera progresiva ante saturación o límites temporales de API."""
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as exc:
            msg = str(exc)
            is_transient = any(
                token in msg.lower()
                for token in (
                    "429", "503", "500", "529", "unavailable", "rate limit",
                    "high demand", "overloaded", "resource_exhausted",
                )
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            match = re.search(r"try again in ([\d.]+)s", msg, re.IGNORECASE)
            wait_sec = (float(match.group(1)) + 0.5) if match else (3.0 * (2 ** attempt))
            await asyncio.sleep(wait_sec)


async def _call_claude_json(
    prompt: str,
    model: str,
    max_output_tokens: int,
) -> tuple[dict, dict]:
    """Invoca a Claude mediante el SDK de Anthropic exigiendo salida JSON pura."""
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    # En Claude Sonnet 5.6 no se envía temperature y el presupuesto incluye razonamiento interno
    max_tokens = max(max_output_tokens, 2048)

    resp = await _retry_transient(
        lambda: client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system="Eres un evaluador científico estricto. Responde ÚNICAMENTE con un objeto JSON válido, sin Markdown ni texto adicional.",
            messages=[{"role": "user", "content": prompt}],
        )
    )
    text_parts = [block.text for block in resp.content if getattr(block, "type", "") == "text"]
    raw_text = "\n".join(text_parts).strip()

    usage = getattr(resp, "usage", None)
    meta = {
        "model": model,
        "tokens_in": int(getattr(usage, "input_tokens", 0) or 0),
        "tokens_out": int(getattr(usage, "output_tokens", 0) or 0),
    }
    return _extract_json(raw_text), meta


async def call_judge_json(
    prompt: str,
    judge_provider: str,
    max_output_tokens: int = MAX_JUDGE_TOKENS,
) -> tuple[dict, dict]:
    """Consulta al juez externo indicado y devuelve (json_parseado, metadatos_de_uso)."""
    cfg = JUDGE_CONFIGS.get(judge_provider)
    if not cfg:
        raise ValueError(
            f"Juez no soportado: '{judge_provider}'. "
            f"Solo se permiten los jueces externos: {list(JUDGE_CONFIGS.keys())}."
        )
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise ValueError(f"Falta la variable de entorno {cfg['env_key']} para el juez '{judge_provider}'.")

    if judge_provider == "claude":
        return await _call_claude_json(prompt, cfg["default_model"], max_output_tokens)

    client = AsyncOpenAI(api_key=api_key, base_url=cfg["base_url"])
    model_name = cfg["default_model"]
    uses_reasoning = cfg.get("reasoning_effort") not in (None, "", "none")
    max_tokens = max(max_output_tokens, 3072 if uses_reasoning else 800)
    last_error = None

    for attempt in range(3):
        params = {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "Eres un evaluador científico estricto. Responde SOLO con un objeto JSON válido y completo.",
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if cfg.get("reasoning_effort"):
            params["reasoning_effort"] = cfg["reasoning_effort"]
        if cfg.get("extra_body"):
            params["extra_body"] = cfg["extra_body"]

        resp = await _retry_transient(lambda p=params: client.chat.completions.create(**p))
        choice = resp.choices[0]
        raw_text = _extract_content_text(choice.message.content)

        if not raw_text:
            last_error = ValueError(f"El juez devolvió una respuesta vacía (finish_reason={choice.finish_reason}).")
            if choice.finish_reason == "length":
                max_tokens = min(max_tokens * 2, 4096)
            await asyncio.sleep(1.0 * (attempt + 1))
            continue

        try:
            parsed = _extract_json(raw_text)
            usage = getattr(resp, "usage", None)
            meta = {
                "model": model_name,
                "tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0),
                "tokens_out": int(getattr(usage, "completion_tokens", 0) or 0),
            }
            return parsed, meta
        except json.JSONDecodeError as exc:
            last_error = exc
            if choice.finish_reason == "length":
                max_tokens = min(max_tokens * 2, 4096)
            await asyncio.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Error en juez {judge_provider} tras 3 intentos: {last_error}")
