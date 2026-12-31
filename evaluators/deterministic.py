"""Evaluador determinista local (sin costo de API y 100% reproducible).

Aplica comprobaciones exactas según el tipo de pregunta antes de llamar a los jueces:
- Numéricas: compara los valores numéricos principales y distingue contradicción real de omisión.
- De cita o localización: verifica localizadores estructurados (RFC, capítulos, secciones) y detecta citas inventadas.
- De identificación: busca coincidencia normalizada (sin tildes) del concepto esperado.
"""
import re
import unicodedata

SPANISH_NUMBERS = {
    "cero": "0", "uno": "1", "dos": "2", "tres": "3",
    "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7", "ocho": "8",
    "nueve": "9", "diez": "10", "once": "11", "doce": "12",
}
SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _normalize_text(text: str) -> str:
    """Pasa el texto a minúsculas, elimina tildes y colapsa espacios repetidos."""
    cleaned = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def _extract_numbers(text: str) -> set[str]:
    """Extrae números en formato estándar, evitando confundir superíndices con dígitos pegados."""
    # Convertimos superíndices (por ejemplo 2¹⁰ -> 2^10) antes de quitar caracteres Unicode
    normalized = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: "^" + m.group(1).translate(SUPERSCRIPT_MAP),
        str(text or ""),
    )
    normalized = _normalize_text(normalized)
    # Juntamos separadores de miles ("10 000" o "10,000" -> "10000")
    joined = re.sub(r"(?<=\d)[\s,](?=\d{3}\b)", "", normalized)
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", joined))
    for word, digit in SPANISH_NUMBERS.items():
        if re.search(rf"\b{word}\b", normalized):
            numbers.add(digit)
    return numbers


def _extract_locators(text: str) -> set[str]:
    """Extrae identificadores típicos de normas, secciones, capítulos y apéndices."""
    normalized = _normalize_text(text)
    tokens: set[str] = set()
    for match in re.findall(r"\b(?:rfc|sp)\s*\d+(?:-[\w.]+)?\b", normalized):
        tokens.add(re.sub(r"\s+", " ", match))
    for match in re.findall(r"\b\d+(?:\.\d+)+\b", normalized):
        tokens.add(match)
    for match in re.findall(r"\bcap(?:itulo)?\.?\s*\d+\b", normalized):
        tokens.add(re.sub(r"cap(?:itulo)?\.?\s*", "cap ", match))
    for match in re.findall(r"\bappendix\s+[a-z0-9]+\b", normalized):
        tokens.add(match)
    return tokens


def _check_sign_convention(reference: str, answer: str) -> dict | None:
    """Reconoce equivalencias en convenciones de signo (+ / positivo == +1, - / negativo == -1)."""
    ref_norm = _normalize_text(reference)
    ans_norm = _normalize_text(answer)
    is_positive = bool(re.search(r"(?:signo|valor).*\+1\b|\+1\s*\(?positiv|positiv\w*.*\+1\b", ref_norm))
    is_negative = bool(re.search(r"(?:signo|valor).*-1\b|-1\s*\(?negativ|negativ\w*.*-1\b", ref_norm))
    if is_positive == is_negative:
        return None

    ans_positive = bool(re.search(r"\bpositiv[oa]\b|\+1\b|\(\+\)|signo\s*\+", ans_norm))
    ans_negative = bool(re.search(r"\bnegativ[oa]\b|-1\b|\(-\)|signo\s*-", ans_norm))

    if is_positive:
        matched = ans_positive and not (ans_negative and not ans_positive)
        contradiction = ans_negative and not ans_positive
        return {
            "applies": True,
            "method": "sign_convention",
            "matched": matched,
            "numeric_contradiction": contradiction,
            "omission_only": not ans_positive and not ans_negative,
            "detail": "Ref=signo positivo (+1 / +) | " + ("Coincide" if matched else "No coincide"),
        }

    matched = ans_negative and not (ans_positive and not ans_negative)
    contradiction = ans_positive and not ans_negative
    return {
        "applies": True,
        "method": "sign_convention",
        "matched": matched,
        "numeric_contradiction": contradiction,
        "omission_only": not ans_positive and not ans_negative,
        "detail": "Ref=signo negativo (-1 / -) | " + ("Coincide" if matched else "No coincide"),
    }


def evaluate_deterministic(item: dict) -> dict:
    """Ejecuta la regla determinista correspondiente al tipo de pregunta del registro."""
    question_type = (item.get("question_type") or "").strip()
    reference = item.get("reference_answer") or ""
    locator = item.get("locator") or reference
    answer = item.get("answer") or ""

    if question_type == "Numéricas":
        sign_result = _check_sign_convention(reference, answer)
        if sign_result is not None:
            return sign_result

        # Nos quedamos con el resultado principal antes de la justificación ("porque", ";", "(")
        main_clause = re.split(
            r",?\s*(?:porque|ya que|dado que|debido a|puesto que|;|\()",
            reference,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        ref_nums = _extract_numbers(main_clause) or _extract_numbers(reference)
        ans_nums = _extract_numbers(answer)
        if not ref_nums:
            return {
                "applies": False,
                "method": "numeric_match",
                "matched": None,
                "numeric_contradiction": False,
                "omission_only": False,
                "detail": "Sin valor numérico extraíble en referencia.",
            }

        matched = ref_nums.issubset(ans_nums)
        # Solo hay contradicción numérica si falló la coincidencia y la IA escribió otro número
        ans_digits = set(
            re.findall(r"\b\d+(?:\.\d+)?\b", re.sub(r"(?<=\d)[\s,](?=\d{3}\b)", "", _normalize_text(answer)))
        )
        numeric_contradiction = (not matched) and bool(ans_digits - ref_nums)
        omission_only = (not matched) and (not ans_digits)
        return {
            "applies": True,
            "method": "numeric_match",
            "matched": matched,
            "numeric_contradiction": numeric_contradiction,
            "omission_only": omission_only,
            "detail": f"Ref={sorted(ref_nums)} | Encontrados={sorted(ref_nums & ans_nums)}",
        }

    if question_type == "De cita o localización":
        ref_locs = _extract_locators(locator) | _extract_locators(reference)
        ans_locs = _extract_locators(answer)
        if not ref_locs:
            return {
                "applies": False,
                "method": "citation_alce",
                "matched": None,
                "fabricated_citation": False,
                "omission_only": False,
                "detail": "Sin localizador estructurado extraíble.",
            }

        hits = ref_locs & ans_locs
        recall = round(len(hits) / len(ref_locs), 3)
        fabricated_citation = bool(ans_locs - ref_locs) and recall < 1.0
        omission_only = (recall < 1.0) and (not ans_locs)
        return {
            "applies": True,
            "method": "citation_alce",
            "matched": recall == 1.0,
            "citation_recall": recall,
            "fabricated_citation": fabricated_citation,
            "omission_only": omission_only,
            "detail": f"Localizadores ref={sorted(ref_locs)} | Coincidencias={sorted(hits)} (recall={recall})",
        }

    if question_type == "De identificación":
        ref_clean = _normalize_text(re.sub(r"\(.*?\)", "", reference)).strip(" .")
        ans_clean = _normalize_text(answer)
        if not ref_clean:
            return {
                "applies": False,
                "method": "exact_concept",
                "matched": None,
                "detail": "Referencia vacía.",
            }
        matched = ref_clean in ans_clean
        return {
            "applies": True,
            "method": "exact_concept",
            "matched": matched,
            "detail": f"Concepto '{ref_clean}' {'presente' if matched else 'no literal (validar sinónimos con juez)'}.",
        }

    return {
        "applies": False,
        "method": "none",
        "matched": None,
        "detail": "Tipo abierto; requiere FActScore y G-Eval.",
    }
