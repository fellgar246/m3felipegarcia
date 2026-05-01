# 🤖 Sistema Multi-Agent con RAG y Observabilidad

**Entregable 3 — AI Engineer | Felipe García**

Sistema de routing inteligente que clasifica automáticamente consultas de empleados (HR, IT Support, Finance) y las dirige a agentes RAG especializados con trazabilidad completa en Langfuse.

---

## Arquitectura

```
Usuario
  │
  ▼
Agente Orquestador (gpt-4o-mini + tool-calling)
  │
  ├─→ 🟢 HR Agent       → ChromaDB (hr_docs)      → Respuesta HR
  ├─→ 🔵 Tech Agent     → ChromaDB (tech_docs)    → Respuesta IT
  └─→ 🟡 Finance Agent  → ChromaDB (finance_docs) → Respuesta Finance
  │
  ▼
Langfuse (tracing completo de cada consulta)
  │
  └─→ 🎁 Evaluator Agent → Score API (relevance, completeness, accuracy 1-10)
```

---

## Estructura del Repositorio

```
m3felipegarcia/
├── src/
│   ├── multi_agent_system.py  ← Entrada: carga datos, vector stores, expone orchestrate()
│   └── agents/
│       ├── orchestrator.py    ← Router (tool-calling) + Langfuse
│       ├── hr_agent.py
│       ├── tech_agent.py
│       └── finance_agent.py
├── evaluator.py               ← Agente evaluador standalone (Bonus)
├── test_queries.json          ← 12 queries de prueba con categoría esperada
├── requirements.txt
├── .env.example
├── .gitignore
├── chroma_db/                  ← Generado al ejecutar (persistencia Chroma; en .gitignore)
└── data/
    ├── hr_docs/               ← Políticas RR. HH. (.txt); ≥50 chunks al indexar
    ├── tech_docs/             ← Documentación IT (.txt); ≥50 chunks al indexar
    └── finance_docs/          ← Políticas financieras (.txt); ≥50 chunks al indexar
```

---

## Requisitos Previos

- Python 3.11+
- Cuenta de OpenAI con créditos (API key)
- Cuenta de Langfuse (gratuita en [cloud.langfuse.com](https://cloud.langfuse.com))

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone <url-del-repositorio>
cd m3felipegarcia
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

python -m pip install --upgrade pip
pip install -r requirements.txt
```

> En macOS/Homebrew, instala siempre dentro del entorno virtual para evitar el error `externally-managed-environment`.

### 3. Configurar variables de entorno

```bash
cp .env.example .env
```

Edita `.env` y completa tus claves:

```env
OPENAI_API_KEY=sk-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

**Cómo obtener las claves de Langfuse:**
1. Ve a [cloud.langfuse.com](https://cloud.langfuse.com) y crea una cuenta gratuita.
2. Crea un nuevo proyecto.
3. Ve a **Settings → API Keys** y copia `Public Key` y `Secret Key`.

---

## Cómo ejecutar el proyecto

La implementación principal está en Python bajo `src/`. No hace falta un notebook: el flujo carga los `.txt` de `data/`, construye o reutiliza Chroma en `chroma_db/` y enruta cada consulta con el orquestador.

### 1. Preparar el entorno

Si aún no configuraste el entorno virtual, dependencias y `.env`, ejecuta desde la raíz del proyecto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Después edita `.env` con tus claves de OpenAI y Langfuse.

### 2. Primera ejecución e índices

Al importar o ejecutar `multi_agent_system.py`, se leen todos los `*.txt` de `data/hr_docs`, `data/tech_docs` y `data/finance_docs`, se fragmentan con el mismo splitter que usa el código (`chunk_size=800`, `overlap=100`) y se escriben tres colecciones en `chroma_db/`. **Si añades o cambias documentos**, borra los índices viejos y vuelve a ejecutar:

```bash
rm -rf chroma_db/
```

### 3. Línea de comandos (consulta única)

```bash
python src/multi_agent_system.py --query "How many vacation days do I get per year?"
```

Opcional: `--session-id` para agrupar trazas en Langfuse.

### 4. Uso como módulo (API en Python)

Desde `m3felipegarcia/`, con el entorno virtual activo y `src` en el path:

```bash
PYTHONPATH=src python -c "
from multi_agent_system import orchestrate
r = orchestrate('When is payroll processed each month?')
print(r['agent_label'], r['answer'][:200], '...')
"
```

O trabajando dentro de `src/`:

```bash
cd src
python -c "from multi_agent_system import orchestrate; print(orchestrate('My VPN is not connecting')['agent_label'])"
```

### 5. Pruebas con `test_queries.json`

`test_queries.json` contiene 12 consultas de ejemplo con el agente esperado (`hr_agent`, `tech_agent` o `finance_agent`). El siguiente comando ejecuta cada consulta, compara el agente elegido por el orquestador contra `expected_agent` y muestra un resumen de aciertos.

Desde la raíz del proyecto, con `.env` configurado y el entorno virtual activo, copia y pega:

```bash
PYTHONPATH=src python - <<'PY'
import json
from multi_agent_system import orchestrate

with open("test_queries.json", encoding="utf-8") as f:
    test_queries = json.load(f)

correct = 0

for item in test_queries:
    result = orchestrate(item["query"])
    actual = result["agent"]
    expected = item["expected_agent"]
    ok = actual == expected
    correct += int(ok)

    status = "OK" if ok else "FAIL"
    print(f"{status} #{item['id']:02d} [{item['category']}]")
    print(f"  Query:    {item['query']}")
    print(f"  Expected: {expected}")
    print(f"  Actual:   {actual}")
    print()

total = len(test_queries)
print(f"Accuracy: {correct}/{total} ({correct / total:.0%})")
PY
```

Cada ejecución llama al modelo y genera trazas en Langfuse. Si es la primera vez que corres el proyecto, también se crearán los índices en `chroma_db/`.

### 6. Langfuse

Abre el proyecto en [cloud.langfuse.com](https://cloud.langfuse.com) (o tu `LANGFUSE_HOST`) y revisa los traces tras cada `orchestrate()`.

### 7. Bonus — evaluador

Ejecuta el evaluador standalone desde la raíz del proyecto con el entorno virtual activo:

```bash
python evaluator.py \
  --query "How many vacation days do I get?" \
  --answer "You get 20 days per year." \
  --agent hr_agent
```

Si quieres asociar los scores a un trace existente en Langfuse, agrega `--trace-id <trace_id>`.

---

## Ejemplos de Uso

Todo en terminal, desde la raíz del proyecto (`m3felipegarcia/`). Configura antes `.env`, crea o activa el entorno virtual y entra al directorio (si ya estás dentro del repo, omite el `cd`):

```bash
cd m3felipegarcia
source .venv/bin/activate
```

### Consulta HR (esperado: HR Agent)

```bash
python src/multi_agent_system.py --query "How many vacation days do I get per year?"
```

### Consulta técnica (esperado: Tech Agent)

```bash
python src/multi_agent_system.py --query "My VPN is not connecting, how do I fix it?"
```

### Consulta de finanzas (esperado: Finance Agent)

```bash
python src/multi_agent_system.py --query "When is payroll processed each month?"
```

El CLI imprime `agent_label`, la consulta y la respuesta. Si quieres el objeto completo (`query`, `agent`, `agent_label`, `answer`, `session_id`) en JSON, copia y pega:

```bash
PYTHONPATH=src python - <<'PY'
import json
from multi_agent_system import orchestrate

r = orchestrate("How many vacation days do I get per year?")
print(json.dumps(r, ensure_ascii=False, indent=2))
PY
```

### Evaluador standalone

Mismo directorio y venv que arriba:

```bash
python evaluator.py \
  --query "How many vacation days do I get?" \
  --answer "You get 20 days per year." \
  --agent hr_agent
```

---

## Notas de Configuración

### ChromaDB
- Los índices se persisten en `./chroma_db/` (carpeta creada automáticamente).
- Tres colecciones separadas: `hr_docs`, `tech_docs`, `finance_docs`.
- El corpus en `data/` está dimensionado para **al menos 50 chunks por dominio** con la configuración de split del código (`RecursiveCharacterTextSplitter`, 800/100).
- Para reindexar tras cambiar documentos: `rm -rf chroma_db/` y vuelve a ejecutar el módulo o el CLI.

### Langfuse
- Cada llamada a `orchestrate()` genera un trace con spans anidados.
- Los traces son visibles inmediatamente en el dashboard de Langfuse.
- Los scores del evaluador (Bonus) aparecen en la pestaña "Scores" de cada trace.

### Costos estimados de OpenAI
- `gpt-4o-mini`: ~$0.0001 por consulta (input) + ~$0.0004 (output).
- `text-embedding-3-small`: ~$0.00002 por 1K tokens al indexar documentos (solo primera vez).
- Ejecutar las 12 queries de test + evaluación: < $0.10 USD total.

---

## Limitaciones Conocidas

1. **Idioma de los documentos**: Los documentos de ejemplo están en inglés. El sistema responde en el idioma de la pregunta (el LLM hace la traducción), pero los chunks recuperados son en inglés.
2. **Sin memoria conversacional**: Cada llamada a `orchestrate()` es independiente. No se mantiene historial entre consultas.
3. **Categorías fijas**: El sistema soporta HR, Tech y Finance. Agregar un nuevo dominio requiere: crear documentos, un nuevo vector store, un prompt especializado, y añadir la tool al orquestador.
4. **trace_id en evaluador**: Para que los scores del evaluador se asocien al trace correcto en Langfuse, se necesita persistir el `trace_id` retornado por el `CallbackHandler`. La implementación actual evalúa los scores en un llamado separado.

---

## Decisiones Técnicas

| Componente | Elección | Justificación |
|---|---|---|
| LLM | `gpt-4o-mini` | Mejor balance costo/calidad para clasificación y RAG |
| Embeddings | `text-embedding-3-small` | Alta calidad semántica, bajo costo |
| Vector Store | ChromaDB | Sin infraestructura, local, fácil de usar con LangChain |
| Orchestration | Tool-calling | Más robusto que clasificación por texto; retorna estructura |
| Tracing | Langfuse `CallbackHandler` | Instrumentación automática sin modificar código de negocio |
| Framework | LangChain LCEL | Pipelines declarativos, composables, production-grade |

---

## Dependencias Principales

```
langchain==0.3.25
langchain-openai==0.3.16
langchain-chroma==0.2.4
langfuse==2.60.3
openai==1.82.0
chromadb>=1.0.9,<2
```

Ver lista completa en `requirements.txt`.
