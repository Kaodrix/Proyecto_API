import asyncio
import json
import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI

load_dotenv()


def resolve_judge_provider(evaluated_provider: str, requested_judge: str = "auto") -> str:
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))

    if requested_judge in ("gemini", "openai"):
        return requested_judge

    prov = (evaluated_provider or "").lower()
    if prov.startswith("gemini") and has_openai:
        return "openai"
    if prov.startswith("openai") and has_gemini:
        return "gemini"
    return "openai" if has_openai else "gemini"


async def _retry_transient(coro_factory, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as e:
            msg = str(e)
            is_transient = any(
                k in msg.lower()
                for k in ("429", "503", "500", "unavailable", "rate limit", "high demand", "overloaded", "resource_exhausted")
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            match = re.search(r"try again in ([\d.]+)s", msg, re.IGNORECASE)
            wait_sec = (float(match.group(1)) + 0.5) if match else (3.0 * (2 ** attempt))
            await asyncio.sleep(wait_sec)


async def call_judge_json(prompt: str, judge_provider: str) -> dict:
    if judge_provider == "openai":
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        resp = await _retry_transient(
            lambda: client.chat.completions.create(
                model=os.getenv("OPENAI_JUDGE_MODEL", "gpt-6.2-sol"),
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
        )
        return json.loads(resp.choices[0].message.content)

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    primary = os.getenv("GEMINI_JUDGE_MODEL", "gemini-helium")
    fallback = "gemini-3.5-flash-lite"

    for model_name in (primary, fallback):
        try:
            resp = await _retry_transient(
                lambda m=model_name: asyncio.to_thread(
                    client.models.generate_content,
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
            )
            return json.loads(resp.text)
        except Exception as e:
            if model_name == fallback or ("503" not in str(e) and "UNAVAILABLE" not in str(e)):
                raise