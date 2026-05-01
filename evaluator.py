"""
evaluator.py — Agente Evaluador (BONUS)
========================================
Evalúa automáticamente respuestas RAG usando la Score API de Langfuse.
Puede usarse como módulo importado desde el notebook o ejecutarse directamente.

Uso desde línea de comandos:
    python evaluator.py --query "..." --answer "..." --agent hr_agent

Uso como módulo:
    from evaluator import evaluate_response
    scores = evaluate_response(query, answer, trace_id, agent_name)
"""

from langfuse import Langfuse
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import os
import json
import argparse
from dotenv import load_dotenv

load_dotenv()


# ── Configuración ─────────────────────────────────────────────────────────────
langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST"),
)

evaluator_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

EVALUATOR_PROMPT = """\
Eres un evaluador experto de sistemas de IA empresarial. Tu tarea es calificar \
la respuesta de un agente de soporte basándote en la pregunta original.

Evalúa en estas 3 dimensiones (escala 1-10):

- relevance (1-10):
    1 = la respuesta es completamente irrelevante a la pregunta
    10 = la respuesta es perfectamente relevante y directamente responde lo preguntado

- completeness (1-10):
    1 = la respuesta es muy parcial, omite aspectos importantes
    10 = la respuesta es exhaustiva y cubre todos los aspectos de la pregunta

- accuracy (1-10):
    1 = la información parece incorrecta o inconsistente
    10 = la información es precisa, bien fundamentada y confiable

Pregunta original: {question}

Respuesta del agente: {answer}

Devuelve ÚNICAMENTE un JSON válido (sin texto adicional, sin markdown):
{{"relevance": <int>, "completeness": <int>, "accuracy": <int>, \
"reasoning": "<una oración explicando los scores>"}}
"""

evaluator_chain = (
    PromptTemplate.from_template(EVALUATOR_PROMPT)
    | evaluator_llm
    | StrOutputParser()
)


def evaluate_response(
    query: str,
    answer: str,
    trace_id: str | None = None,
    agent_name: str = "unknown",
    verbose: bool = False,
) -> dict:
    """
    Evalúa una respuesta RAG en 3 dimensiones y opcionalmente registra los scores en Langfuse.

    Args:
        query:      Pregunta original del usuario.
        answer:     Respuesta generada por el agente RAG.
        trace_id:   ID del trace de Langfuse al que asociar los scores (opcional).
        agent_name: Nombre del agente que generó la respuesta (usado como prefijo en el score name).
        verbose:    Si True, imprime los resultados en consola.

    Returns:
        dict: {"relevance": int, "completeness": int, "accuracy": int,
               "reasoning": str, "avg": float}
    """
    raw = evaluator_chain.invoke({"question": query, "answer": answer})

    try:
        scores = json.loads(raw)
    except json.JSONDecodeError:
        scores = {
            "relevance": 5,
            "completeness": 5,
            "accuracy": 5,
            "reasoning": f"JSON parse error. Raw output: {raw[:200]}",
        }

    # Calcular promedio
    scores["avg"] = round(
        (scores.get("relevance", 0) + scores.get("completeness", 0) +
         scores.get("accuracy", 0)) / 3,
        2,
    )

    # Registrar en Langfuse vía Score API si se provee trace_id
    if trace_id:
        for dimension in ["relevance", "completeness", "accuracy"]:
            if dimension in scores:
                try:
                    langfuse_client.score(
                        trace_id=trace_id,
                        name=f"{agent_name}_{dimension}",
                        value=float(scores[dimension]),
                        comment=scores.get("reasoning", ""),
                    )
                except Exception as e:
                    print(
                        f"  ⚠️  Error registrando score '{dimension}' en Langfuse: {e}")
        langfuse_client.flush()

    if verbose:
        print(f"\n📊 Evaluación de respuesta [{agent_name}]")
        print(f"   Relevance:    {scores.get('relevance')}/10")
        print(f"   Completeness: {scores.get('completeness')}/10")
        print(f"   Accuracy:     {scores.get('accuracy')}/10")
        print(f"   Promedio:     {scores.get('avg')}/10")
        print(f"   Reasoning:    {scores.get('reasoning')}")

    return scores


def evaluate_batch(results: list[dict], verbose: bool = True) -> list[dict]:
    """
    Evalúa un batch de resultados del sistema multi-agent.

    Args:
        results: Lista de dicts con keys: query, answer, agent, trace_id (opcional).
        verbose: Imprimir tabla de resultados.

    Returns:
        Lista de dicts con los scores añadidos.
    """
    evaluated = []
    for r in results:
        scores = evaluate_response(
            query=r["query"],
            answer=r["answer"],
            trace_id=r.get("trace_id"),
            agent_name=r.get("agent", "unknown"),
            verbose=False,
        )
        evaluated.append({**r, "scores": scores})

    if verbose:
        print(
            f"\n{'#':<4} {'Agente':<20} {'Relevance':>10} {'Completeness':>13} {'Accuracy':>9} {'Avg':>6}")
        print("-" * 68)
        for i, r in enumerate(evaluated, 1):
            s = r["scores"]
            print(
                f"{i:<4} {r.get('agent', 'unknown'):<20} "
                f"{s.get('relevance', '-'):>10} "
                f"{s.get('completeness', '-'):>13} "
                f"{s.get('accuracy', '-'):>9} "
                f"{s.get('avg', 0):>6.1f}"
            )

        avg_scores = {
            dim: sum(r["scores"].get(dim, 0)
                     for r in evaluated) / len(evaluated)
            for dim in ["relevance", "completeness", "accuracy", "avg"]
        }
        print("-" * 68)
        print(
            f"{'PROMEDIO':<24} "
            f"{avg_scores['relevance']:>10.1f} "
            f"{avg_scores['completeness']:>13.1f} "
            f"{avg_scores['accuracy']:>9.1f} "
            f"{avg_scores['avg']:>6.1f}"
        )
        print(f"\n📊 Score global del sistema: {avg_scores['avg']:.1f}/10")

    return evaluated


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evalúa una respuesta RAG con el Agente Evaluador."
    )
    parser.add_argument("--query", required=True,
                        help="Pregunta original del usuario.")
    parser.add_argument("--answer", required=True,
                        help="Respuesta del agente RAG.")
    parser.add_argument("--agent", default="unknown",
                        help="Nombre del agente (hr_agent, tech_agent, finance_agent).")
    parser.add_argument("--trace-id", default=None,
                        help="Trace ID de Langfuse para asociar los scores.")
    args = parser.parse_args()

    evaluate_response(
        query=args.query,
        answer=args.answer,
        trace_id=args.trace_id,
        agent_name=args.agent,
        verbose=True,
    )
