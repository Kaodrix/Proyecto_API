# Proyecto API: Evaluación Comparativa de Alucinaciones en LLMs

Plataforma automatizada en **Python (FastAPI)** diseñada para consultar de forma estandarizada múltiples asistentes de inteligencia artificial generativa (LLMs), evaluar sus respuestas mediante un *pipeline* híbrido (verificación determinística, NLI local y jueces LLM externos bajo el paradigma *LLM-as-a-Judge*), y exportar los resultados consolidados a una plantilla estructurada de Excel para su análisis estadístico.

Este repositorio sirve como soporte tecnológico para el benchmark de 1,200 preguntas técnicas de ingeniería ($N = 6{,}000$ respuestas evaluadas).

---

## Estructura del Proyecto

```text
Proyecto_API-develop/
├── main.py                              # Servidor principal FastAPI y endpoints REST
├── providers.py                         # Conectores y estandarización de llamadas a las APIs de LLMs
├── convert_csv_to_plantilla.py          # Utilidad para migrar/convertir salidas CSV a la plantilla Excel
├── requirements.txt                     # Dependencias de Python del proyecto
├── evaluators/                          # Módulos del pipeline de evaluación
│   ├── __init__.py
│   ├── pipeline.py                      # Orquestador del flujo completo de evaluación
│   ├── cache.py                         # Sistema de caché para evitar llamadas/evaluaciones duplicadas
│   ├── deterministic.py                 # Evaluadores basados en reglas y métricas determinísticas
│   ├── nli_local.py                     # Evaluación local de Inferencia en Lenguaje Natural (NLI)
│   ├── llm_client.py                    # Cliente genérico para consultar modelos jueces externos
│   ├── unified_judge.py                 # Juez LLM unificado (escala Likert 0-5, alucinación, tipo de error)
│   ├── geval.py                         # Evaluador basado en rúbricas estilo G-Eval
│   └── excel_export.py                  # Exportación automatizada de resultados a Excel
├── static/
│   └── index.html                       # Interfaz web ligera para operar y monitorear el sistema
└── templates/
    └── Plantilla_Evaluacion_5_IAs_6000.xlsx  # Plantilla base con la estructura de las 6,000 evaluaciones
```

---

## Funcionalidades Principales

1. **Consulta estandarizada a proveedores (`providers.py`):** Envía *prompts* idénticos y parámetros controlados (temperatura mínima, sin historial de conversación y sin búsqueda web externa) a los modelos evaluados.
2. **Pipeline de evaluación híbrido (`evaluators/`):**
   - **Reglas determinísticas (`deterministic.py`):** Comprobaciones rápidas de formato y coincidencia frente a criterios de aceptación.
   - **NLI Local (`nli_local.py`):** Detección local de implicación o contradicción semántica con respecto al *ground truth*.
   - **Jueces LLM externos (`unified_judge.py`, `geval.py`, `llm_client.py`):** Calificación independiente (escala 0–5, detección binaria de alucinación y clasificación `Error_Tipo`) para reducir sesgos de auto-preferencia.
   - **Caché (`cache.py`):** Persistencia local de evaluaciones intermedias para optimizar tiempo y costos de API.
3. **Exportación estructurada (`excel_export.py` & `convert_csv_to_plantilla.py`):** Consolida las respuestas y métricas en `Plantilla_Evaluacion_5_IAs_6000.xlsx`, listo para ser procesado en notebooks de análisis estadístico (Python/R).
4. **Interfaz web (`static/index.html`):** Panel frontal sencillo servido directamente por FastAPI para lanzar ejecuciones y revisar el estado del proceso.

---

## Requisitos Previos

- **Python 3.10+**
- Claves de API (*API Keys*) vigentes para los proveedores de LLMs que se deseen consultar y para los jueces externos configurados.

---

## Instalación y Configuración

1. **Clonar o descomprimir el repositorio y entrar al directorio:**
   ```bash
   cd Proyecto_API-develop
   ```

2. **Crear y activar un entorno virtual:**
   ```bash
   python -m venv venv
   # En Windows:
   venv\Scripts\activate
   # En Linux / macOS:
   source venv/bin/activate
   ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurar las variables de entorno:**
   Crea un archivo `.env` en la raíz del proyecto (o exporta las variables en tu sistema) con las credenciales necesarias para tus proveedores y jueces LLM (por ejemplo, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `MISTRAL_API_KEY`, `QWEN_API_KEY`, etc., según estén declaradas en `providers.py` y `evaluators/llm_client.py`).

---

## Forma de Ejecución

### 1. Iniciar el servidor FastAPI y la interfaz web
Ejecuta el servidor con `uvicorn`:
```bash
uvicorn main:app --reload
```
Una vez iniciado, abre tu navegador en:
- **Interfaz web:** `http://127.0.0.1:8000`
- **Documentación interactiva de la API (Swagger):** `http://127.0.0.1:8000/docs`

### 2. Convertir salidas CSV a la plantilla de Excel (Opcional)
Si dispones de resultados exportados previamente en formato CSV y deseas volcarlos a la plantilla oficial:
```bash
python convert_csv_to_plantilla.py
```

---

## Salida de Datos
El sistema actualiza y exporta la información en formato `.xlsx` respetando la estructura de `templates/Plantilla_Evaluacion_5_IAs_6000.xlsx`, incluyendo el identificador de pregunta, modelo evaluado, respuesta generada, puntuaciones de los jueces externos, indicador de alucinación y tipo de error.