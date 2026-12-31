# Evaluación Comparativa de Alucinaciones en LLMs

Este repositorio reúne la herramienta que usamos para evaluar **alucinaciones factuales** en cinco asistentes conversacionales de IA sobre un banco de **1,200 preguntas técnicas de ingeniería** (6,000 respuestas en total).

El flujo está pensado para ser reproducible y económico: todas las IAs responden en modo *libro cerrado* (sin internet, temperatura `0.0` y formato de texto plano), sus respuestas se guardan en una caché SQLite local para no pagar dos veces por lo mismo, y luego pasan por un *pipeline* híbrido que combina reglas deterministas, NLI local y un panel de jueces externos independientes.

## Cómo está organizado el repositorio

```text
Proyecto_API/
├── main.py                                   # Servidor FastAPI y endpoints REST
├── providers.py                              # Conectores de las 5 IAs evaluadas
├── run_benchmark_batches.py                  # Ejecutor por lotes (p. ej. 12 lotes de 100 preguntas)
├── consolidate_batches.py                    # Consolidador independiente de lotes CSV -> CSV único (y Excel opcional)
├── convert_csv_to_template.py                # Convierte uno o más CSV a la plantilla Excel de Colab
├── requirements.txt                          # Dependencias de Python
├── .env.example                              # Plantilla de variables de entorno (sin claves reales)
├── preguntas_benchmark.xlsx                  # Banco de preguntas de ingeniería
├── evaluators/
│   ├── __init__.py
│   ├── cache.py                              # Caché persistente en SQLite (cache/api_cache.db)
│   ├── deterministic.py                      # Reglas exactas (numéricas, citas/localizadores e identificación)
│   ├── nli_local.py                          # Consistencia factual local con mDeBERTa-v3 (sin costo de API)
│   ├── llm_client.py                         # Cliente de jueces externos (Mistral, Qwen y Claude)
│   ├── unified_judge.py                      # Evaluación en 1 sola llamada por juez (FActScore + G-Eval)
│   ├── geval.py                              # Reglas de puntuación entera (0-5), alucinación y tipo de error
│   ├── pipeline.py                           # Orquestador del panel y lógica de consenso/desempate
│   └── excel_export.py                       # Relleno automático de la plantilla Excel para Colab
├── static/
│   └── index.html                            # Interfaz web ligera para pruebas rápidas y revisión visual
└── templates/
    └── Plantilla_Evaluacion_5_IAs_6000.xlsx  # Plantilla oficial con estructura y fórmulas para Colab
```

## Cómo funciona la evaluación

1. **Consulta a los 5 modelos (`providers.py`):** se envían las mismas preguntas a Gemini, OpenAI, DeepSeek, Grok y Meta AI con parámetros fijos y sin acceso a internet. Cada proveedor se activa automáticamente si encuentra su clave en `.env`.
2. **Validación local gratuita (`deterministic.py` y `nli_local.py`):** antes de gastar cuota de jueces, se comprueban valores numéricos, citas estructuradas y consistencia semántica con NLI en local.
3. **Panel de jueces externos (`evaluators/pipeline.py`):** para evitar sesgos de auto-preferencia, los jueces no forman parte de los modelos evaluados. **Mistral** y **Qwen** califican en paralelo (escala `0–5`, nivel de alucinación y tipo de error) y **Claude** entra como árbitro solo cuando discrepan en 2 o más puntos o no coinciden en la presencia de alucinación.
4. **Caché local (`evaluators/cache.py`):** tanto respuestas como veredictos se almacenan en `cache/api_cache.db`, lo que permite pausar, retomar o re-exportar sin repetir llamadas.

## Instalación rápida

Necesitas **Python 3.10 o superior** y las API keys de los proveedores que vayas a consultar.

```bash
# 1. Crear y activar el entorno virtual
python -m venv .venv
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Linux / macOS:
source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar tus claves sin subirlas a Git
copy .env.example .env   # En Linux/macOS usa: cp .env.example .env
```

Abre `.env` y completa las claves que tengas activas (al menos un proveedor evaluado y dos jueces externos para ejecutar el panel).

## Modos de uso

### 1. Ejecutar el benchmark completo por lotes (recomendado)
Procesa el banco en bloques manejables (por defecto 12 lotes de 100 preguntas), guarda cada `batch_XX.csv` en `batch_outputs/` y al terminar genera automáticamente el CSV consolidado y la plantilla Excel lista para Google Colab:

```bash
python run_benchmark_batches.py --input preguntas_benchmark.xlsx --batch-size 100
```

Si quieres correr solo un rango de lotes o re-exportar sin volver a consultar APIs:

```bash
# Correr solo los lotes 1 al 3
python run_benchmark_batches.py --input preguntas_benchmark.xlsx --batch-size 100 --start-batch 1 --end-batch 3

# Re-generar CSV consolidado y Excel a partir de los lotes ya guardados
python run_benchmark_batches.py --export-only --output-dir batch_outputs
```

### 2. Consolidar lotes CSV por separado (sin APIs)
Si ya tienes tus archivos `batch_01.csv..batch_12.csv` (o los nombres anteriores `lote_01.csv..lote_12.csv`) y solo necesitas unirlos en un archivo único:

```bash
python consolidate_batches.py --input-dir batch_outputs --output consolidated_batches.csv
```

También puedes pedirle que genere la plantilla Excel en el mismo comando:

```bash
python consolidate_batches.py --input-dir batch_outputs --output consolidated_batches.csv --excel-out Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx
```

### 3. Convertir CSV sueltos a la plantilla Excel
Si exportaste resultados desde la interfaz web o tienes varios CSV específicos que deseas combinar en la plantilla de Colab:

```bash
python convert_csv_to_template.py batch_01.csv batch_02.csv -o Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx
```

### 4. Usar la interfaz web local
Ideal para probar pocas preguntas, revisar respuestas en pantalla o cargar directamente un Google Sheet compartido:

```bash
uvicorn main:app --reload
```

Luego abre `http://127.0.0.1:8000` en tu navegador (o `http://127.0.0.1:8000/docs` para probar los endpoints desde Swagger).

## Seguridad y archivos ignorados

El archivo `.gitignore` está configurado para bloquear automáticamente credenciales (`.env`, llaves, tokens), cachés SQLite (`cache/`, `*.db`), pesos de modelos descargados, lotes y resultados personales (`batch_outputs/`, `salidas_lotes/`, `consolidated_*.csv`, `*_FINAL.xlsx`, `*.zip`) y archivos temporales del editor o de Excel (`~$*.xlsx`). Antes de hacer `git push`, basta con revisar `git status` para confirmar que solo subes código y plantillas base.
