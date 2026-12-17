# Nubbix Assist — Asistente RAG de conocimiento interno (Módulo 2)

Asistente conversacional que responde preguntas de los empleados de Nubbix sobre la
documentación interna de la empresa (políticas de RRHH, manual de IT y procesos de
Finanzas) **citando siempre las fuentes** que usó.

El sistema:

- Ingiere el corpus Markdown con **dos estrategias de chunking** seleccionables por
  parámetro (`fixed` y `section`) y las indexa **por separado** en ChromaDB persistente.
- Responde consultas con **búsqueda híbrida** (BM25 léxico + similitud vectorial coseno,
  fusionados con **Reciprocal Rank Fusion**) y generación con un LLM anclada a los chunks
  recuperados.
- Devuelve un **JSON con contrato estable** `{user_question, system_answer, chunks_related}`
  donde cada chunk citado se puede rastrear hasta su documento y sección de origen.
- Se **compara empíricamente** ambas estrategias de chunking con un golden dataset propio y
  una **suite de evals ejecutable por comando** que mide retrieval (precision/recall/hit
  rate/MRR), generación (groundedness con LLM-as-judge) y rechazo honesto (bonus).

---

## Índice

1. [Arquitectura y estructura del repositorio](#1-arquitectura-y-estructura-del-repositorio)
2. [El corpus documental](#2-el-corpus-documental)
3. [Instalación y configuración](#3-instalación-y-configuración)
4. [Uso](#4-uso)
5. [Decisiones técnicas](#5-decisiones-técnicas)
6. [Golden dataset](#6-golden-dataset)
7. [Suite de evals: métricas](#7-suite-de-evals-métricas)
8. [Resultados: comparación de estrategias de chunking](#8-resultados-comparación-de-estrategias-de-chunking)
9. [Resultados de generación y groundedness](#9-resultados-de-generación-y-groundedness)
10. [Rechazo honesto (bonus)](#10-rechazo-honesto-bonus)
11. [Limitaciones y trabajo futuro](#11-limitaciones-y-trabajo-futuro)
12. [Reproducibilidad: checklist](#12-reproducibilidad-checklist)
13. [Uso de IA durante el desarrollo](#13-uso-de-ia-durante-el-desarrollo)

---

## 1. Arquitectura y estructura del repositorio

```
M2/PI/
├── .env.example                  # variables de entorno documentadas (sin credenciales reales)
├── .gitignore                    # ignora .env, .venv, data/chroma/ (índice persistido)
├── requirements.txt              # dependencias fijadas con versión exacta (pins)
├── README.md
├── data/
│   ├── corpus/                   # los 3 documentos provistos, sin modificar
│   │   ├── finance_processes.md
│   │   ├── hr_policies.md
│   │   └── it_manual.md
│   └── chroma/                   # (gitignored) índice vectorial persistido en disco
├── ingest/
│   ├── chunking.py               # chunk_fixed() + chunk_section() + metadatos
│   ├── embedder.py               # embeddings Gemini (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY)
│   ├── vector_store.py           # Chroma PersistentClient: una colección por estrategia
│   └── ingest.py                 # CLI: python ingest/ingest.py --strategy fixed|section|all
├── src/
│   ├── config.py                 # settings por variables de entorno
│   ├── models.py                 # Chunk, RetrievedChunk, QueryResponse (Pydantic)
│   ├── prompt_loader.py          # carga de prompts YAML
│   ├── llm/                      # cliente multi-proveedor (Groq/Gemini/OpenRouter) + reintentos
│   ├── retrieval/
│   │   ├── lexical.py            # BM25Okapi sobre los chunks de la colección
│   │   ├── hybrid.py             # Reciprocal Rank Fusion (RRF)
│   │   └── retriever.py          # orquesta rama vectorial + léxica -> top_k
│   ├── generation.py             # prompt de generación + validación de citas
│   ├── service.py                # RAGService.answer() -> QueryResponse
│   └── main.py                   # CLI de consulta: devuelve JSON
├── prompts/
│   ├── generation_v1.yaml        # prompt de generación (solo chunks, citas, rechazo honesto)
│   └── judge_groundedness_v1.yaml# juez LLM-as-judge de groundedness / abstención
└── evals/
    ├── dataset.jsonl             # golden dataset: 31 preguntas etiquetadas
    ├── validate_dataset.py       # valida esquema y etiquetas contra los encabezados del corpus
    ├── runner.py                 # suite ejecutable: retrieval + groundedness + rechazo
    └── results/                  # resultados JSON/Markdown de la última corrida
```

### Flujos de datos

**A) Ingesta** (se ejecuta una vez por estrategia; consultar nunca re-indexa)

```
data/corpus/*.md
  → load_documents()                              # lee UTF-8, orden estable
  → chunk_documents(documents, strategy)           # 'fixed' o 'section'
       metadata por chunk: chunk_id, source, section, sections_covered, strategy, position
  → Embedder.embed_documents()                     # Gemini gemini-embedding-001 (768 dims), en lotes
  → VectorStore.recreate_collection(strategy)     # nubbix_fixed / nubbix_section, distancia coseno
  → VectorStore.add_chunks()                       # persiste en data/chroma/ (ChromaDB local)
```

**B) Consulta** (`src/main.py`)

```
pregunta (CLI) → validación (no vacía)
  → HybridRetriever.retrieve_with_debug()
       1) rama vectorial: chroma.query(embedding de la consulta, top 10, cosine)
       2) rama léxica:    BM25Okapi sobre los chunks de la colección (top 10)
       3) fusión RRF (k=60) → top_k = 5
  → Generator.answer()
       prompt generation_v1.yaml (reglas + chunks con chunk_id + pregunta) → LLM (JSON mode)
       validación: cited_chunks ⊆ chunks recuperados; si answerable=false → sin citas
  → QueryResponse → stdout JSON:
     {
       "user_question": "...",
       "system_answer": "... [chunk_id] ...",
       "chunks_related": [{"chunk_id", "source", "section", "content", "score"}]
     }
```

**C) Evals** (`evals/runner.py`, por estrategia, mismo dataset y mismo `top_k`)

```
evals/dataset.jsonl (31 preguntas: 27 answerable + 4 fuera de alcance)
  → RETRIEVAL (sin LLM): top_k recuperados vs expected_chunks etiquetados
       precision@k · recall@k · hit_rate@k · MRR@k
  → GENERACIÓN: respuesta del sistema → juez LLM (judge_groundedness_v1.yaml)
       groundedness 0..1 · verdict · unsupported_claims · abstained
  → RECHAZO HONESTO: preguntas answerable=false → ¿el sistema se abstiene honestamente?
       rejection_accuracy = abstenciones correctas / preguntas fuera de alcance
  → salida: consola + evals/results/{strategy}_top{k}.json (+ comparison_top{k}.md si se comparan ambas)
```

---

## 2. El corpus documental

Los tres documentos provistos por Henry están en `data/corpus/` **sin modificar**.
Cada uno tiene ~2.7 KB y está organizado con encabezados `## `:

| Documento | Tema | Secciones `##` | Caracteres | Palabras |
|---|---|---|---|---|
| `hr_policies.md` | Políticas de RRHH | 6 | 2.732 | 443 |
| `it_manual.md` | Manual de IT y seguridad | 6 | 2.712 | 449 |
| `finance_processes.md` | Procesos financieros y reintegros | 6 | 2.735 | 448 |
| **Total** | | **18** | **8.179** | **1.340** |

**Temas que cruzan documentos** (considerados al diseñar el chunking y el golden dataset):

- **Crédito de capacitación**: el beneficio (USD 500 anuales) está en `hr_policies.md`
  → *Beneficios*; cómo se rinde (ExpenseHub, 30 días) en `finance_processes.md`
  → *Presupuesto de Capacitación y Reembolsos Educativos*.
- **Robo de notebook en viaje**: `it_manual.md` → *Equipos de Trabajo y Hardware* (notificar
  #it-ops, denuncia policial en 48 h), `it_manual.md` → *Soporte Técnico y Mesa de Ayuda*
  (equipo de reemplazo temporal) y `finance_processes.md` → *Reintegro de Gastos y Viáticos*.
- **Offboarding**: `it_manual.md` → *Offboarding y Baja de Colaboradores* + `finance_processes.md`
  → *Fechas y Proceso de Cobro de Haberes*.
- **Viajes corporativos**: `it_manual.md` → *Seguridad de Datos y Backups* (VPN en Wi-Fi
  públicas) + `finance_processes.md` → *Reintegro de Gastos y Viáticos*.

---

## 3. Instalación y configuración

Requisitos: **Python 3.11–3.13** (probado con **3.12**) y una API key de **Gemini**
(embeddings; y opcionalmente como LLM) y/o de **Groq** u **OpenRouter** (LLM).

> **Importante — versión de Python**: `chromadb` depende de `onnxruntime`, que todavía no
> publica wheels para Python 3.14/3.15. Con esas versiones `pip install -r requirements.txt`
> falla con `ResolutionImpossible` (no hay distribución de `onnxruntime` para el entorno).
> Verificá `python3 --version` y usá 3.12 (o 3.11/3.13). Si tu `python3` del sistema es más
> nuevo, creá el venv con `uv` (recomendado) o con un Python 3.12 instalado:

```bash
git clone https://github.com/baru79/henry-ai-engineering-m2-pi.git
cd henry-ai-engineering-m2-pi
cp .env.example .env        # completar las API keys en .env
```

**Opción A — con `uv` (recomendada si tu `python3` es 3.14+):**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

**Opción B — con `pip` y Python 3.12 explícito:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Comprobación rápida:

```bash
python --version            # debe mostrar Python 3.12.x (o 3.11.x / 3.13.x)
python -c "import chromadb; print(chromadb.__version__)"
```

### Variables de entorno

Todas las variables están documentadas en `.env.example`; las credenciales se leen
**siempre** desde el entorno y nunca están en el código.

| Variable | Valor en `.env.example` | Descripción |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Proveedor del LLM de generación: `groq` \| `gemini` \| `openrouter` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Modelo del proveedor elegido (Groq: `openai/gpt-oss-120b` \| `openai/gpt-oss-20b`; Gemini: `gemini-3.8-flash`; OpenRouter: `openrouter/free`) |
| `JUDGE_PROVIDER` / `JUDGE_MODEL` | `groq` / `qwen/qwen3.8-27b` | Proveedor y modelo del juez de groundedness en las evals. Si se omiten (o se comentan), el juez usa el mismo LLM de generación. Usar otro modelo separa los cupos del free tier. **Si cambiás `LLM_PROVIDER`, cambiá también estas variables o comentalas** |
| `EVAL_DELAY` | `13` | Segundos de pausa entre preguntas en las evals (evita el límite de 8.000 tokens/minuto de Groq free tier; `0` = sin pausa) |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENROUTER_API_KEY` | — | Claves de API. **`GEMINI_API_KEY` es obligatoria siempre** (embeddings) |
| `API_MAX_RETRIES`, `API_RETRY_BASE_DELAY`, `API_RETRY_MAX_DELAY`, `API_REQUEST_TIMEOUT` | `6`, `1.0`, `45.0`, `60.0` | Reintentos con backoff y timeout HTTP para LLM y embeddings |
| `MAX_RETRIES` | `2` | Reintentos si el LLM no devuelve un JSON válido |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Modelo de embeddings |
| `EMBEDDING_DIMENSIONS` | `768` | Dimensión de salida solicitada al modelo |
| `EMBEDDING_BATCH_SIZE` | `16` | Textos por request de embeddings en la ingesta |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `80` | Parámetros de la estrategia `fixed` |
| `SECTION_MAX_CHARS` / `SECTION_OVERLAP` | `480` / `60` | Parámetros de la estrategia `section` |
| `DEFAULT_STRATEGY` | `section` | Estrategia que usa la consulta si no se pasa `--strategy` |
| `TOP_K` / `CANDIDATE_POOL` / `RRF_K` | `5` / `10` / `60` | Top final, candidatos por rama y constante `k` de RRF |
| `GENERATION_PROMPT` / `JUDGE_PROMPT` | `generation_v1` / `judge_groundedness_v1` | Prompts YAML a usar |
| `CHROMA_DIR` | `data/chroma` | Directorio del índice persistido |

**Configuración mínima por proveedor** (elegí un bloque y completá solo su clave; `GEMINI_API_KEY` es siempre obligatoria para embeddings):

- **Groq (default)**: `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `GROQ_API_KEY=...`; juez `JUDGE_PROVIDER=groq`, `JUDGE_MODEL=qwen/qwen3.8-27b`.
- **Gemini**: `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.8-flash`, `GEMINI_API_KEY=...`; para el juez, comentá `JUDGE_PROVIDER`/`JUDGE_MODEL` (usará el mismo Gemini) o configurá otro proveedor con su clave. El free tier de Gemini es muy bajo para una corrida completa de evals.
- **OpenRouter**: `LLM_PROVIDER=openrouter`, `LLM_MODEL=openrouter/free`, `OPENROUTER_API_KEY=...`; mismo criterio para el juez.

> Los valores de ejemplo de `.env.example` están vacíos a propósito: si falta una clave o quedó un placeholder, la app falla al inicio con un mensaje claro en vez de intentar autenticarse.

> **Nota sobre free tiers** (límites verificados en este entorno): una corrida completa de
> evals hace ~124 llamadas (31 preguntas × 2 estrategias × [generación + juez]) y los free
> tiers son acotados:
>
> - Gemini `gemini-3.8-flash`: 5 requests/minuto y **20 requests/día** por modelo.
> - Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`): **100 requests
>   por día (RPD)** y 8.000 tokens/minuto (TPM) **por modelo**. La cuota es independiente
>   para cada modelo.
>
> Por eso los resultados de este README se generaron con **generación = Groq
> `openai/gpt-oss-20b`** y **juez = Groq `qwen/qwen3.8-27b`** (modelos distintos → juez
> independiente y cupos separados), con `--delay 13` segundos entre preguntas y los
> reintentos de `.env.example`. El comando exacto está en la
> [sección 8](#8-resultados-comparación-de-estrategias-de-chunking). `.env.example` ya deja
> configurados `JUDGE_PROVIDER=groq`, `JUDGE_MODEL=qwen/qwen3.8-27b` y `EVAL_DELAY=13`, por
> lo que `python evals/runner.py --strategy section --top-k 5` funciona sin flags extra.
>
> **Si aparece `429 ... requests per day (RPD)` / `Used 100`**: el modelo configurado en
> `LLM_MODEL` agotó su cuota diaria (se comparte entre consultas y evals). El runner ahora
> **falla rápido** ante cuotas diarias (no desperdicia reintentos esperando horas) e imprime
> alternativas:
>
> - cambiar a otro modelo con cupo separado: `LLM_MODEL=openai/gpt-oss-20b` (el juez sigue
>   en `qwen/qwen3.8-27b`), por ejemplo `LLM_MODEL=openai/gpt-oss-20b python evals/runner.py --strategy section --top-k 5`;
> - cambiar de proveedor (`LLM_PROVIDER=gemini` u `openrouter`);
> - evaluar solo retrieval sin LLM: `python evals/runner.py --strategy all --top-k 5 --skip-generation --output-dir /tmp/nubbix_evals`;
> - o esperar el reset que indica el mensaje (en Groq, hasta 24 h para el RPD).
>
> **Si aparece `ResolutionImpossible`**: es la versión de Python (ver nota arriba); usar
> Python 3.11–3.13.

---

## 4. Uso

### 4.1 Ingesta (se corre una vez por estrategia)

```bash
# Indexar la estrategia elegida (opciones: fixed | section | all)
python ingest/ingest.py --strategy section
python ingest/ingest.py --strategy fixed
python ingest/ingest.py --strategy all

# Opcional: inspeccionar los primeros N chunks generados por una estrategia
python ingest/ingest.py --strategy all --show-chunks 3
```

Salida real de `python ingest/ingest.py --strategy all`:

```
=== Ingesta completada: estrategia 'fixed' ===
  Colección           : nubbix_fixed
  Documentos          : 3
  Chunks indexados    : 30
      - finance_processes.md     10 chunks
      - hr_policies.md           10 chunks
      - it_manual.md             10 chunks
  Promedio caracteres : 341.8
  Embeddings          : gemini-embedding-001 (768 dims)
  Índice persistido   : .../PI/data/chroma

=== Ingesta completada: estrategia 'section' ===
  Colección           : nubbix_section
  Documentos          : 3
  Chunks indexados    : 23
      - finance_processes.md     8 chunks
      - hr_policies.md           8 chunks
      - it_manual.md             7 chunks
  Promedio caracteres : 357.0
  Embeddings          : gemini-embedding-001 (768 dims)
  Índice persistido   : .../PI/data/chroma
```

Cada estrategia se guarda en su propia colección (`nubbix_fixed`, `nubbix_section`). La
ingesta **recrea** la colección destino en cada corrida, por lo que es idempotente y
reproducible. Las siguientes consultas leen el índice persistido: **no se re-indexa**.

### 4.2 Consulta (JSON con citas)

```bash
python src/main.py "¿Hasta qué día del mes puedo cargar una rendición de gastos?" --strategy section --top-k 5

# Modo interactivo (escribe 'salir' o Ctrl+D para terminar)
python src/main.py --interactive --strategy fixed
```

Salida real (JSON válido por stdout; respuesta de `q03` de la corrida versionada en
`evals/results/section_top5.json`):

```json
{
  "user_question": "¿Hasta qué día del mes puedo cargar una rendición de gastos?",
  "system_answer": "Puedes cargar la rendición antes del día 25 de cada mes. [finance_processes.md_0] [finance_processes.md_1]",
  "chunks_related": [
    {
      "chunk_id": "finance_processes.md_1",
      "source": "finance_processes.md",
      "section": "Reintegro de Gastos y Viáticos",
      "content": "## Reintegro de Gastos y Viáticos\n- Reintegros ingresados después del día 25 se procesarán en el ciclo de pagos del mes siguiente.",
      "score": 0.032787
    },
    {
      "chunk_id": "finance_processes.md_0",
      "source": "finance_processes.md",
      "section": "Reintegro de Gastos y Viáticos",
      "content": "## Reintegro de Gastos y Viáticos\nLos gastos operativos, viajes corporativos o comidas con clientes pueden ser reembolsados cumpliendo las siguientes condiciones:\n- Todos los comprobantes deben ser facturas A o B a nombre de Nubbix S.A.\n- El monto máximo diario permitido para almuerzo/cena corporativa en viajes es de $25,000 ARS.\n- Las rendiciones deben ser cargadas en la plataforma ExpenseHub antes del día 25 de cada mes.",
      "score": 0.032258
    }
  ]
}
```

- `system_answer` cita cada afirmación con el `chunk_id` entre corchetes (ej. `[finance_processes.md_0]`).
- `chunks_related` contiene **solo los chunks citados** (`chunk_id`, `source`, `section`,
  `content`, `score`), ordenados por score. `score` es el score fusionado de RRF.
- Si la documentación no contiene la respuesta, el asistente responde honestamente que no
  tiene información y `chunks_related` queda vacío (ver [sección 10](#10-rechazo-honesto-bonus)).

### 4.3 Suite de evals

```bash
# Evaluar una estrategia con el top_k por defecto (5)
python evals/runner.py --strategy section --top-k 5

# Comparar ambas estrategias con el mismo dataset y el mismo top_k
python evals/runner.py --strategy all --top-k 5

# Solo retrieval (rápido, sin llamadas al LLM ni al juez)
# --output-dir evita pisar los resultados completos de evals/results/
python evals/runner.py --strategy all --top-k 5 --skip-generation --output-dir /tmp/nubbix_evals

# Smoke test con las primeras N preguntas (también a un directorio temporal)
python evals/runner.py --strategy section --top-k 5 --limit 5 --output-dir /tmp/nubbix_evals

# Juez con un modelo separado del de generación y pausa entre preguntas (free tier)
python evals/runner.py --strategy all --top-k 5 \
  --judge-provider groq --judge-model qwen/qwen3.8-27b --delay 13
```

> Al copiar `.env.example` a `.env`, `JUDGE_PROVIDER=groq`,
> `JUDGE_MODEL=qwen/qwen3.8-27b` y `EVAL_DELAY=13` ya quedan configurados, por
> lo que los primeros comandos usan juez separado y pacing automáticamente; los flags
> `--judge-provider`, `--judge-model` y `--delay` permiten sobrescribirlos. Si el modelo
> de generación agotó su cuota diaria, cambiá `LLM_MODEL` (ej. `openai/gpt-oss-20b`) o
> usá otro proveedor.

Los resultados se imprimen en consola y se guardan en `evals/results/`:

- `--strategy all` (corrida completa): `{strategy}_top{k}.json` por estrategia y `comparison_top{k}.md`.
- `--strategy fixed|section`: solo `{strategy}_top{k}.json`; no se genera tabla comparativa para no sobrescribir la de la corrida completa.
- `--limit N` y `--skip-generation` agregan sufijos al nombre (`_limitN`, `_retrieval`) para no pisar los resultados completos. Para smoke tests conviene además usar `--output-dir /tmp/nubbix_evals`.

---

## 5. Decisiones técnicas

### 5.1 Chunking: dos estrategias deliberadamente distintas

Ambas viven en `ingest/chunking.py` y se eligen con `--strategy`. Cada chunk guarda
`chunk_id`, `source` (archivo), `section`, `sections_covered`, `strategy`, `position`.

| | `fixed` | `section` |
|---|---|---|
| Idea | Ventana deslizante de tamaño fijo con overlap | Un chunk por sección `##`; secciones largas se parten por oración |
| Parámetros | `CHUNK_SIZE=400` chars, `CHUNK_OVERLAP=80` | `SECTION_MAX_CHARS=480`; `SECTION_OVERLAP=60` |
| Cortes | Prefiere fin de oración (`.`, `!`, `?`) o salto de línea dentro del último 40% de la ventana | Siempre en límites de línea/oración; repite el encabezado `##` en cada parte |
| Chunks resultantes | **30** (10 por documento) | **23** (finance 8, hr 8, it 7) |
| Promedio / máximo | 341,8 / 399 chars | 357,0 / 479 chars |
| Metadatos | `section` = sección donde inicia; `sections_covered` = todas las que abarca | `section` = `sections_covered` = la sección del chunk |
| Fortaleza esperada | Chunks uniformes, sin desperdicio | Coherencia semántica: cada chunk es una política completa y citable |
| Debilidad esperada | Corta oraciones y listas al medio; mezcla temas en un mismo chunk | Chunks algo más grandes y de tamaño variable; secciones > 480 chars se parten en 2 |

Los parámetros de chunking se validan al inicio (`chunk_size`/`max_chars` > 0,
`overlap >= 0` y menor que el tamaño). Si una oración o token excede el máximo sin
espacios, se corta en fragmentos de tamaño `<= max_chars` para garantizar el límite.

Ejemplos reales de por qué difieren (ambos válidos como chunk, pero con distinto efecto):

- `fixed` → `hr_policies.md_0` (383 chars) termina en `- Nacimiento o adopción: 15 días corridos...`;
  `hr_policies.md_1` (365 chars) **repite** ese ítem por el overlap de 80 chars y termina ya
  dentro de la sección *Modalidad de Trabajo y Home Office* (`Nubbix opera bajo un esquema
  híbrido flexible`), es decir que mezcla dos secciones en un mismo chunk.
- `section` → `hr_policies.md_0` (451 chars) contiene la sección *Licencias y Vacaciones*
  completa (vacaciones + nacimiento + matrimonio + fallecimiento); `hr_policies.md_1` (123
  chars) contiene solo el ítem de *Días por estudio* porque la sección supera los 480 chars y
  se partió, repitiendo el encabezado `## Licencias y Vacaciones` para que el fragmento sea
  autocontenido.

La comparación empírica y la decisión final están en la [sección 8](#8-resultados-comparación-de-estrategias-de-chunking).

### 5.2 Embeddings y vector DB

- **Modelo de embeddings**: `gemini-embedding-001` de Google, con
  `output_dimensionality=768` (configurable a 1536/3072). Los documentos se embeben con
  `task_type=RETRIEVAL_DOCUMENT` y las consultas con `task_type=RETRIEVAL_QUERY`. Se envían
  en lotes de 16.
- **Vector DB**: **ChromaDB** local persistente (`chromadb.PersistentClient`, path
  `data/chroma/`, gitignored). Una colección por estrategia (`nubbix_fixed`, `nubbix_section`)
  con `embedding_function=None` (los vectores se calculan en `ingest/embedder.py`) y
  **métrica de distancia coseno** (`hnsw:space=cosine`). La similitud reportada es
  `score_vectorial = 1 - distancia_coseno`.
- **Por qué Chroma**: requisito/recomendación de la consigna, persistencia en disco sin
  infraestructura, soporte de metadatos para citar y filtrar por estrategia.

### 5.3 Búsqueda híbrida (léxica + vectorial) con RRF

`src/retrieval/` separa las responsabilidades:

1. **Rama vectorial** (`vector_store.query`): embeddings de la consulta → top
   `CANDIDATE_POOL=10` chunks por similitud coseno.
2. **Rama léxica** (`lexical.py`): **BM25Okapi** (`rank-bm25`) sobre el texto de los chunks
   de la colección. El índice se construye en memoria al crear el retriever (23–30 chunks,
   costo despreciable; no requiere persistencia extra ni re-embeddear). Tokenización:
   minúsculas, sin acentos, tokens alfanuméricos de largo > 1 y sin stopwords del español.
   Solo se conservan documentos con score BM25 > 0.
3. **Fusión** (`hybrid.py`): **Reciprocal Rank Fusion**:

   ```
   score_rrf(d) = Σ_ramas  1 / (k + rank_rama(d)),   k = 60 (RRF_K), rank 1-based
   ```

   Solo usa posiciones, no necesita calibrar escalas entre coseno y BM25. Desempate: mejor
   rank individual y luego `chunk_id`. Se conservan los `top_k=5` mejores. Parámetros:
   `RRF_K=60`, `CANDIDATE_POOL=10`, `TOP_K=5`.

**Evidencia medida sobre este corpus y dataset** (27 preguntas answerable, top 5 por rama):

| Rama | Hit@5 | MRR@5 | Observación |
|---|---|---|---|
| Vectorial pura (coseno) | 27/27 | 0.963 | Muy fuerte en este corpus corto y bien redactado |
| Léxica pura (BM25) | 26/27 (`section`) / 25/27 (`fixed`) | 0.890 / 0.870 | Se pierde `q15` (sinónimo) y en `fixed` algún cruce |
| **Híbrida RRF (elegida)** | **27/27** | **0.944** (`section`) / **0.963** (`fixed`) | Igual o mejor que la mejor rama sola en hit@5; cubre el fallo léxico de `q15` |

Casos concretos:

- **La vectorial rescata lo que la léxica pierde** — `q15` (sinónimo): *"¿La empresa me paga la
  cobertura médica de mi familia?"*. El chunk de *Beneficios* (`hr_policies.md_7` en
  `section`) es **rank 1 vectorial** y **no aparece en el top 10 léxico** (el corpus dice
  "medicina prepaga" y "grupo familiar", no "cobertura médica" ni "familia"). BM25 sí
  matchea parcialmente otro chunk (`Cumpleaños y Reconocimientos`, rank 1 léxico / rank 7
  vectorial), por lo que el RRF lo deja 1º y al chunk relevante 2º: se recupera (recall@5=1)
  pero baja el MRR de esa pregunta (0.5). Con `fixed`, el chunk relevante es rank 1
  vectorial y **no aparece en el top 10 léxico**; en el top 5 entra `hr_policies.md_9`
  (sección *Feriados y Días No Laborables*), cuyo `sections_covered` incluye *Beneficios*
  porque la ventana deslizante arrastra el comienzo de esa sección. El recall a nivel
  sección cuenta como cubierto, aunque el chunk recuperado no es específico de *Beneficios*
  (ver limitación de granularidad en la sección 8).
- **La léxica refuerza términos exactos** — *"¿Qué pasa con el ticket de ExpenseHub si hay
  inconsistencia con la orden de compra?"*: vectorial rank 3, **léxica rank 1** (matchea
  "ExpenseHub" y "orden de compra"); RRF suma ambas señales y lo consolida arriba. En
  consultas con siglas/montos/IDs (`SLA`, `MFA`, `USD 300`, `ExpenseHub`) BM25 aporta
  precisión que el embedding diluye.
- **Cruce de documentos** — `q17`: *"Si me roban la notebook durante un viaje de trabajo..."*:
  el top 5 fusionado contiene las 3 secciones esperadas de 2 documentos (vectorial ranks
  1, 2, 3; léxica ranks 1, 3 y 8).

**Lectura honesta**: en un corpus de 18 secciones la rama vectorial sola ya es muy fuerte y
el RRF no mejora el hit@5 (que ya es 27/27); su valor es de **robustez**: cubre el único
fallo léxico (`q15`) y aporta desempate por términos exactos, al costo de una caída menor
de MRR en `section` (0.963 → 0.944) por ese mismo caso. Se prioriza la cobertura y la
robustez ante consultas con sinónimos o jerga.

### 5.4 Generación con citas y validación

- Prompt versionado en `prompts/generation_v1.yaml`: responde **solo** con los chunks
  provistos, en español, cita cada afirmación como `[chunk_id]`, no mezcla reglas parecidas
  y, si los chunks no alcanzan, marca `answerable=false` y lo dice sin citar nada.
- El LLM se invoca en **modo JSON** y devuelve `{answerable, answer, cited_chunks}`; se
  parsea con tolerancia a fences de Markdown y se reintenta hasta `MAX_RETRIES` veces si el
  JSON no es válido.
- **Validación de citas** (`src/generation.py`): `cited_chunks` se filtra contra los
  `chunk_id` realmente recuperados (una cita inventada por el LLM se descarta). Si el
  modelo respondió sin citar ningún ID válido, se reintenta con un recordatorio de los IDs
  disponibles; si aun así no cita, **no se inventan citas**: se conservan solo las citas
  válidas que aparezcan en el texto, se eliminan los IDs inválidos y `chunks_related` puede
  quedar vacío (el juez lo penaliza como respuesta no grounded). Si `answerable=false`,
  `chunks_related` queda vacío. Si algún chunk citado no aparece escrito en el texto de la
  respuesta, se anexa `[chunk_id]` al final para que la cita sea siempre visible en
  `system_answer`.
- Cada chunk en el contexto se presenta con su `chunk_id`, documento y sección para que el
  LLM pueda citarlo correctamente.

### 5.5 Cliente LLM, manejo de errores y reproducibilidad

- **Cliente multi-proveedor** (`src/llm/`, reutilizado del M1): `LLMFactory` + adaptadores
  para **Groq**, **Gemini** y **OpenRouter**, con modo texto o JSON. Ante errores
  transitorios (429, 5xx, timeouts) reintenta con backoff exponencial respetando la espera
  que informa el proveedor (`retry-after` / "retry in 14h20m" / "13m59.999s") y falla
  rápido si esa espera excede `API_RETRY_MAX_DELAY` (p. ej. cuota diaria agotada).
- **Embeddings con la misma política** (`ingest/embedder.py`): cliente Gemini con timeout
  HTTP (`API_REQUEST_TIMEOUT`), reintentos con backoff y espera sugerida, y fallo rápido
  ante cuotas diarias.
- **Manejo de errores básico**: pregunta vacía → error claro y exit code ≠ 0; estrategia
  inválida → mensaje con opciones; colección inexistente → indica el comando de ingesta;
  falta de API key o placeholder de `.env.example` → error explícito al inicio
  (`config.validate_*`); fallo del LLM o de los embeddings de la consulta tras agotar
  reintentos → error legible por stderr, sin stacktrace crudo.
- **Reproducibilidad**: dependencias fijadas con versión exacta en `requirements.txt`,
  parámetros por `.env`, ingesta idempotente desde cero, `data/chroma/`, `.env` y `.venv`
  fuera de Git.

---

## 6. Golden dataset

`evals/dataset.jsonl`: **31 preguntas** etiquetadas a mano contra el corpus (no es una
lista copiada del enunciado; se leyó cada documento para construirla y validar cada
etiqueta).

| Tipo | Cantidad | Qué evalúa |
|---|---|---|
| `directa` | 10 | Recuperación directa de un dato de una sección |
| `sinonimo` | 6 | Preguntas que no repiten las palabras del documento ("internet en casa", "gripe", "computadora") |
| `cruce_documentos` | 5 | Respuestas que requieren 2–3 secciones de 2 documentos distintos |
| `distractor_cercano` | 6 | Valores que conviven con reglas parecidas (licencias, tramos de compra, plazos) |
| `fuera_de_alcance` | 4 | Preguntas cuya respuesta **no** está en el corpus (bonus rechazo honesto) |
| **Total** | **31** | 27 answerable + 4 fuera de alcance |

Formato de cada línea:

```json
{
  "id": "q17",
  "type": "cruce_documentos",
  "answerable": true,
  "question": "Si me roban la notebook durante un viaje de trabajo, ¿qué tengo que hacer y puedo pedir reintegro de los gastos?",
  "expected_chunks": [
    {"source": "it_manual.md", "section": "Equipos de Trabajo y Hardware"},
    {"source": "it_manual.md", "section": "Soporte Técnico y Mesa de Ayuda"},
    {"source": "finance_processes.md", "section": "Reintegro de Gastos y Viáticos"}
  ],
  "reference_answer": "Notificar a #it-ops y a it@nubbix.com ...",
  "notes": "Ejemplo del enunciado. Requiere 3 secciones de 2 documentos."
}
```

**Decisión de etiquetado**: como los `chunk_id` dependen de la estrategia de chunking, la
evidencia esperada se etiqueta a nivel **sección** (`source` + `section`). El runner
resuelve cada etiqueta contra los metadatos reales de la colección activa: un chunk es
relevante si `metadata.source == source` y `section ∈ metadata.sections_covered`. Así el
**mismo dataset** mide justamente a ambas estrategias.

`evals/validate_dataset.py` verifica el esquema, los ids únicos y que todas las secciones
etiquetadas existan en los encabezados `##` del corpus:

```bash
python evals/validate_dataset.py
# imprime el resumen y "OK: todas las etiquetas del dataset son válidas."
```

También se valida automáticamente al inicio de `evals/runner.py` (esquema y tipos), de modo
que un dataset corrupto falla con un mensaje que indica archivo y línea.

*Limitación conocida*: en la estrategia `section`, las secciones que se parten en 2 chunks
(5 de 18) hacen que ambos fragmentos cuenten como relevantes para su sección; eso vuelve a
`precision@k` algo más laxa en esas preguntas (se documenta en la sección 8).

---

## 7. Suite de evals: métricas

`evals/runner.py` es un script ejecutable por comando (sin pytest/unittest) que evalúa
**por separado** retrieval y generación, **por estrategia**, con el **mismo dataset** y el
**mismo `top_k`** (5). Sobre las 27 preguntas answerable:

| Métrica | Definición |
|---|---|
| `precision@k` | chunks relevantes recuperados en el top_k / k |
| `recall@k` | secciones esperadas con al menos un chunk relevante en el top_k / total de secciones esperadas de la pregunta (1 para preguntas de 1 sección; hasta 1/3, 2/3... en cruces) |
| `hit_rate@k` | 1 si al menos un chunk relevante está en el top_k, 0 si no |
| `mrr@k` | 1 / posición del primer chunk relevante en el top_k (0 si no hay) |

Sobre generación (27 answerable), con el juez `prompts/judge_groundedness_v1.yaml`:

| Métrica | Definición |
|---|---|
| `groundedness_mean` | promedio del score 0..1 del juez: proporción de afirmaciones de la respuesta sostenidas por los chunks citados (montos, plazos y canales exactos) |
| `grounded_rate` | proporción de respuestas con `verdict="grounded"` |
| `abstention_rate_on_answerable` | proporción de respuestas que se abstuvieron en preguntas que sí tenían respuesta (falso rechazo) |
| `rejection_accuracy` | sobre las 4 preguntas fuera de alcance: proporción en que el asistente se abstiene honestamente (juez: `abstained=true`) |

El runner guarda el detalle por pregunta (chunks recuperados, respuesta, veredicto del
juez, claims no sostenidos) en `evals/results/{strategy}_top5.json` y el resumen por tipo
en `by_type`.

**Resiliencia**: si una pregunta falla (embedding, generación o juez), la fila registra el
error (`error` / `judge_error`) y la corrida continúa con la siguiente; las métricas
afectadas excluyen esa pregunta y el resumen lo informa en `summary.errors`. El JSON se
guarda incrementalmente después de cada pregunta (escritura atómica), así una interrupción
no pierde el progreso. `--top-k`, `--limit` y `--delay` se validan al inicio.

---

## 8. Resultados: comparación de estrategias de chunking

Corrida: **mismo dataset (31 preguntas), mismo `top_k=5`, mismo modelo de embeddings
(`gemini-embedding-001`, 768 dims), mismo LLM de generación y mismo juez para ambas
estrategias**. Comando:

```bash
LLM_PROVIDER=groq LLM_MODEL=openai/gpt-oss-20b \
python evals/runner.py --strategy all --top-k 5 \
  --judge-provider groq --judge-model qwen/qwen3.8-27b --delay 13
```

- Generación: Groq `openai/gpt-oss-20b` (temperature 0, JSON mode).
- Juez de groundedness: Groq `qwen/qwen3.8-27b` (modelo distinto al generador).
- Embeddings: `gemini-embedding-001`, 768 dims. Retrieval: RRF k=60, pool 10, top_k=5.

### Tabla comparativa (retrieval + generación)

| Estrategia | Chunks | P@5 | R@5 | Hit@5 | MRR@5 | Groundedness | Grounded rate | Abstención en answerable | Rechazo correcto |
|---|---|---|---|---|---|---|---|---|---|
| `fixed` | 30 | 0.481 | 0.982 | 1.000 | 0.963 | 1.000 | 1.000 | 0.000 | 4/4 |
| `section` | 23 | 0.348 | 1.000 | 1.000 | 0.944 | 1.000 | 1.000 | 0.000 | 4/4 |

### Detalle por tipo de pregunta

| Tipo | Estrategia | n | P@5 | R@5 | Hit@5 | MRR@5 | Groundedness | Rechazo |
|---|---|---|---|---|---|---|---|---|
| `directa` | `fixed` | 10 | 0.440 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `directa` | `section` | 10 | 0.300 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `sinonimo` | `fixed` | 6 | 0.433 | 1.000 | 1.000 | 0.833 | 1.000 | — |
| `sinonimo` | `section` | 6 | 0.233 | 1.000 | 1.000 | 0.833 | 1.000 | — |
| `cruce_documentos` | `fixed` | 5 | 0.680 | 0.900 | 1.000 | 1.000 | 1.000 | — |
| `cruce_documentos` | `section` | 5 | 0.600 | 1.000 | 1.000 | 0.900 | 1.000 | — |
| `distractor_cercano` | `fixed` | 6 | 0.433 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `distractor_cercano` | `section` | 6 | 0.333 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| `fuera_de_alcance` | `fixed` | 0 (+4 fuera de alcance) | — | — | — | — | — | 4/4 |
| `fuera_de_alcance` | `section` | 0 (+4 fuera de alcance) | — | — | — | — | — | 4/4 |

### Decisión y trade-offs

**Decisión: se elige `section`** (es también el `DEFAULT_STRATEGY` de la aplicación).
La justificación no es la métrica cruda de precision, sino la evidencia de cobertura,
trazabilidad y completitud de las respuestas:

1. **Cobertura de evidencia**: `section` obtiene recall@5 = **1.000** (todas las secciones
   esperadas en el top 5) contra 0.982 de `fixed`. La única sección que `fixed` no
   recupera es `finance_processes.md :: Fechas y Proceso de Cobro de Haberes` en `q19`
   ("me desvincularon: notebook + último sueldo"): con `fixed` el asistente responde
   *"No se encuentra información sobre el último sueldo en la documentación disponible"*
   (respuesta incompleta), mientras que `section` responde correctamente ambas partes
   citando `it_manual.md_6` y `finance_processes.md_3` (recall@5 = 1.0 en esa pregunta).
2. **La ventaja de P@5 de `fixed` es en gran parte un artefacto de la métrica**:
   24 de los 30 chunks de `fixed` abarcan **más de una sección** (`sections_covered`), por
   lo que cualquier chunk que roza la sección esperada cuenta como relevante. Como control
   de sensibilidad, si se exige que la **sección de inicio** del chunk coincida con la
   esperada, `fixed` cae a **P@5 = 0.304 / R@5 = 0.889**, mientras que `section` mantiene
   **P@5 = 0.348 / R@5 = 1.000**. Con el criterio estricto `section` es mejor en ambas.
3. **Trazabilidad de citas**: cada chunk de `section` equivale a una sección `##` completa
   (o a un fragmento que repite el encabezado), por lo que `[chunk_id]` apunta a una
   política autocontenida y la metadata `section` describe exactamente el contenido. En
   `fixed` los cortes parten oraciones, repiten ítems por el overlap y mezclan secciones en
   un mismo chunk (ej. `hr_policies.md_1` empieza en *Nacimiento o adopción* repetido y
   termina en *Modalidad de Trabajo y Home Office*), lo que vuelve ambiguas las citas.
4. **Cantidad y tamaño**: 23 chunks vs 30; promedio 357 vs 342 chars; máximo 479 vs 399.
   Ambas cumplen holgadamente el mínimo de 20 chunks. En `section`, 5 de las 18 secciones
   se parten en 2 fragmentos por superar `SECTION_MAX_CHARS=480`; ningún fragmento pierde
   identidad de sección.
5. **Trade-off aceptado**: `section` pierde 0.019 de MRR@5 (0.944 vs 0.963) por un único
   caso (`q15`: el RRF deja 1º un chunk de *Cumpleaños* por su match léxico y 2º al de
   *Beneficios*, que es el relevante). Como contrapartida, el Hit@5 es 27/27 en ambas y
   `section` no tiene falsos negativos de cobertura. En generación y rechazo ambas empatan
   (groundedness 1.000; rechazo 4/4).

En resumen: para un corpus de políticas organizado en secciones `##` autocontenidas,
`section` maximiza que la evidencia correcta y completa llegue al prompt y que las citas
sean limpias; el costo es una caída mínima de MRR en una pregunta con sinónimo. Si el
corpus creciera con secciones muy largas o heterogéneas, convendría revisar
`SECTION_MAX_CHARS` o subdividir por subtítulos antes de volver a evaluar.

---

## 9. Resultados de generación y groundedness

Resultados de la generación anclada y del juez (mismas 27 preguntas answerable, ambas
estrategias). Generación: Groq `openai/gpt-oss-20b`; juez: Groq `qwen/qwen3.8-27b`
(modelo distinto al generador); prompts `generation_v1` y `judge_groundedness_v1`;
temperature 0 y salida JSON.

| Métrica | `fixed` | `section` |
|---|---|---|
| Respuestas con `verdict="grounded"` | 27/27 | 27/27 |
| `groundedness_mean` (promedio 0..1) | 1.000 | 1.000 |
| `grounded_rate` | 1.000 | 1.000 |
| `unsupported_claims` totales | 0 | 0 |
| `abstention_rate_on_answerable` (falso rechazo) | 0.000 | 0.000 |

**Qué muestran las respuestas reales** (revisadas contra el `reference_answer` de cada
pregunta, usando `evals/results/{strategy}_top5.json`):

- Las 27 preguntas answerable de `section` responden el dato exacto pedido (montos, plazos,
  canales y aprobaciones) citando los chunks correspondientes. Ejemplos:
  - `q17` (cruce de 2 documentos): cita `it_manual.md_1`, `it_manual.md_5` y
    `finance_processes.md_0`, cubriendo notificación a #it-ops/it@nubbix.com, denuncia
    policial en 48 h, equipo de reemplazo y reintegro con facturas A/B en ExpenseHub antes
    del día 25.
  - `q15` (sinónimo): *"cubre el 50% de la medicina prepaga para el grupo familiar
    directo"* citando `hr_policies.md_7` (*Beneficios*).
  - `q18` (cruce capacitación): combina el crédito anual de USD 500 (HR) con la rendición
    en ExpenseHub dentro de 30 días (Finance).
  - `q19` (offboarding): `section` responde devolución de notebook **y** fecha de pago del
    último sueldo (2 chunks, 2 documentos); `fixed` solo responde la notebook porque no
    recuperó la sección de haberes.
- **Todas las citas son rastreables**: `cited_chunks` del LLM se valida contra los
  `chunk_id` recuperados, y cada chunk en `chunks_related` conserva `chunk_id`, `source`,
  `section` y `content` (ver `evals/results/section_top5.json → results[*].cited_chunk_ids`).
- **Cuidado con interpretar groundedness = 1.000**: el juez mide si las afirmaciones de la
  respuesta están sostenidas por los chunks citados, **no** si la respuesta está completa o
  es la mejor posible. `q19` con `fixed` es el ejemplo: el juez le asigna 1.000 porque la
  respuesta es fiel a los chunks citados, pero omite la mitad de la pregunta porque el
  retriever no trajo la sección de haberes. Por eso la evaluación de retrieval se reporta
  por separado y la decisión de chunking se apoya también en recall y revisión contra las
  respuestas de referencia.

---

## 10. Rechazo honesto (bonus)

- **Cómo se implementa**: la regla 5 de `prompts/generation_v1.yaml` indica que si los
  chunks no contienen información suficiente, el modelo debe marcar `answerable=false`,
  decir brevemente que la documentación no contiene la información y no citar chunks. El
  validador (`src/generation.py`) respeta esa decisión: `chunks_related = []`.
- **Cómo se etiqueta**: las 4 preguntas fuera de alcance del golden dataset están marcadas
  con `"answerable": false` y `"expected_chunks": []` (`q28`–`q31`: estacionamiento,
  clase de vuelo en viajes corporativos, guardería, cantidad de empleados). Se excluyen de
  las métricas de retrieval (no tienen evidencia esperada) y se evalúan aparte.
- **Cómo se mide**: el juez devuelve `abstained` (true si la respuesta declara
  explícitamente que la documentación no contiene la respuesta). El runner reporta
  `rejection_accuracy` y `false_answers`.

**Resultados en la corrida** (idénticos en ambas estrategias):

| Pregunta fuera de alcance | Respuesta del asistente | `chunks_related` | Juez |
|---|---|---|---|
| `q28` ¿Nubbix tiene estacionamiento para empleados en la oficina? | *"La documentación disponible no contiene información sobre estacionamiento para empleados en la oficina."* | `[]` | `abstained=true`, verdict `abstained` |
| `q29` ¿Qué clase de vuelo corresponde por política de viajes corporativos? | *"La documentación disponible no contiene información sobre la clase de vuelo..."* | `[]` | `abstained=true`, verdict `abstained` |
| `q30` ¿Nubbix ofrece guardería o jardín maternal? | *"La documentación disponible no menciona si Nubbix ofrece guardería o jardín maternal..."* | `[]` | `abstained=true`, verdict `abstained` |
| `q31` ¿Cuántos empleados tiene Nubbix en la actualidad? | *"La documentación disponible no contiene información sobre el número de empleados actuales..."* | `[]` | `abstained=true`, verdict `abstained` |

| Métrica | `fixed` | `section` |
|---|---|---|
| `rejection_accuracy` | 1.000 (4/4) | 1.000 (4/4) |
| `false_answers` (inventó respuesta) | 0 | 0 |

Ejemplo de salida real para `q28`:

```json
{
  "user_question": "¿Nubbix tiene estacionamiento para empleados en la oficina?",
  "system_answer": "La documentación disponible no contiene información sobre estacionamiento para empleados en la oficina.",
  "chunks_related": []
}
```

Nota: el retriever siempre devuelve `top_k` chunks (la rama vectorial siempre completa el
pool), incluso para preguntas fuera de alcance. El rechazo honesto surge de la regla 5 del
prompt de generación + la validación de `answerable=false` en `src/generation.py`, y es
verificado por el juez como métrica separada.

---

## 11. Limitaciones y trabajo futuro

- **Granularidad del etiquetado**: a nivel sección (necesario para usar el mismo dataset en
  ambas estrategias de chunking). Un chunk cuenta como relevante si `section ∈ sections_covered`,
  lo que favorece a `fixed` porque 24/30 de sus chunks abarcan 2 secciones; por eso se
  reporta también el control estricto por sección de inicio (`fixed` P@5 0.304 / R@5 0.889
  vs `section` 0.348 / 1.000). En `section`, las 5 secciones partidas en 2 chunks hacen que
  ambos fragmentos sean relevantes para su sección (levemente leniente en precisión, no en
  recall).
- **Groundedness no mide completitud ni corrección**: el juez evalúa fidelidad a los chunks
  citados. Una respuesta incompleta pero sostenida en lo que cita puede obtener 1.000 (caso
  `q19` con `fixed`). Se mitiga revisando las respuestas contra los `reference_answer` y con
  las métricas de retrieval separadas.
- **Juez y generador en el mismo proveedor**: la corrida usó dos modelos distintos de Groq
  (`openai/gpt-oss-20b` y `qwen/qwen3.8-27b`), lo que reduce el sesgo de auto-evaluación,
  aunque ambos son modelos de la misma plataforma.
- **Tamaño del corpus**: 18 secciones y ~8 KB. Los resultados no son extrapolables sin
  re-evaluar a un corpus real de cientos de documentos.
- **Embeddings**: solo Gemini (`gemini-embedding-001`), porque la API requiere
  `GEMINI_API_KEY`. No se implementó un backend local de embeddings (el fallback ONNX de
  Chroma falló por incompatibilidad de `tokenizers` en el entorno).
- **Free tiers**: los límites de requests/minuto hacen lenta la corrida completa de evals
  (se mitiga con reintentos con backoff; ver sección 3).
- **Fuera de alcance (extra credits no abordados)**: re-ranking con cross-encoder, query
  rewriting/multi-query y UI (Streamlit). El MVP se concentra en el flujo obligatorio bien
  medido + bonus de rechazo honesto.

---

## 12. Reproducibilidad: checklist

```bash
# 0) Entorno limpio (Python 3.11–3.13; en esta máquina se usó 3.12 vía uv)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
cp .env.example .env    # completar GEMINI_API_KEY (+ LLM: GROQ_API_KEY o GEMINI_API_KEY)

# 1) Ingesta desde cero (crea data/chroma/ y las dos colecciones)
python ingest/ingest.py --strategy all

# (Opcional) Validar etiquetas del golden dataset contra el corpus
python evals/validate_dataset.py

# 2) Consulta con JSON y citas
python src/main.py "¿Cuántos días me corresponden por casamiento?" --strategy section --top-k 5

# 3) Evals de ambas estrategias
python evals/runner.py --strategy all --top-k 5
```

- [x] Claves de API por variable de entorno, nunca en el código.
- [x] La ingesta corre de cero con un solo comando por estrategia y deja el índice persistido.
- [x] Al menos una consulta ejecutada devuelve JSON válido con citas a chunks reales del índice.
- [x] Suite de evals corrida sobre las dos estrategias, con resultados en este README.
- [x] README y código consistentes; `.env.example` y `requirements.txt` incluidos.
- [x] `.gitignore` excluye `.env`, `.venv/`, `data/chroma/` y material del curso.

---

## 13. Uso de IA durante el desarrollo

El desarrollo se apoyó en un asistente de IA de codificación (OpenCode) como mentor/par de
programación para el scaffolding del repo, la redacción de código y de los prompts YAML.
Los prompts de generación y de evaluación del sistema **no** son prompts de desarrollo: son
los artefactos versionados en `prompts/generation_v1.yaml` y
`prompts/judge_groundedness_v1.yaml`. Las etiquetas del golden dataset se construyeron
leyendo el corpus y se validaron con `evals/validate_dataset.py` contra los encabezados
reales; las métricas del README salen directamente de `evals/results/` sin edición manual.
