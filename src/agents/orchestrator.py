"""
Agente Orquestador — clasifica la intención del usuario y enruta
condicionalmente a los agentes RAG especializados (HR, Tech, Finance).

Exporta:
    ROUTING_TOOLS  — definición de tools para el LLM router
    AGENT_LABELS   — mapa de nombre → label de display
    classify_intent(query, llm_router, langfuse_handler) → str
    orchestrate(query, agent_map, llm_router, get_handler_fn, session_id) → dict
"""

from langchain_core.messages import HumanMessage
from langfuse.callback import CallbackHandler

# ── Tool definitions para tool-calling ───────────────────────────────────────
# Cada tool describe el dominio que cubre su agente especializado.
# El LLM router selecciona la tool más adecuada para cada consulta.
ROUTING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "hr_agent",
            "description": (
                "Handle HR (Human Resources) queries. Use for questions about: "
                "vacation days, leave policies, sick leave, maternity/paternity leave, "
                "employee benefits, health insurance, retirement plans, performance reviews, "
                "onboarding, code of conduct, remote work policy, disciplinary processes, "
                "and any other employee-employer relationship topics."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tech_agent",
            "description": (
                "Handle IT Support and technical queries. Use for questions about: "
                "VPN connection problems, password resets, software installation requests, "
                "hardware issues, laptop requests, system access, MFA setup, "
                "security incidents, network issues, and any other technical IT support needs."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finance_agent",
            "description": (
                "Handle Finance and accounting queries. Use for questions about: "
                "expense reports, reimbursements, payroll dates, salary payments, "
                "purchase orders, invoices, budget requests, corporate credit cards, "
                "team lunch limits, travel expense policies, and any financial processes."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

AGENT_LABELS = {
    "hr_agent": "🟢 HR Agent",
    "tech_agent": "🔵 Tech Agent",
    "finance_agent": "🟡 Finance Agent",
}


def classify_intent(
    query: str,
    llm_router,
    langfuse_handler: CallbackHandler,
) -> str:
    """
    Clasifica la intención de la consulta usando tool-calling.

    Args:
        query:            Pregunta del usuario.
        llm_router:       ChatOpenAI con temperature=0 para clasificación determinista.
        langfuse_handler: CallbackHandler para tracing del span de clasificación.

    Returns:
        Nombre del agente seleccionado: "hr_agent" | "tech_agent" | "finance_agent"
    """
    response = llm_router.invoke(
        [HumanMessage(content=query)],
        tools=ROUTING_TOOLS,
        config={"callbacks": [langfuse_handler]},
    )

    if not response.tool_calls:
        # Fallback conservador: HR cubre la mayoría de consultas genéricas
        return "hr_agent"

    return response.tool_calls[0]["name"]


def orchestrate(
    query: str,
    agent_map: dict,
    llm_router,
    get_handler_fn,
    session_id: str = "default-session",
) -> dict:
    """
    Punto de entrada del sistema multi-agent.

    1. Crea un trace de Langfuse para la consulta.
    2. Clasifica la intención (orquestador con tool-calling).
    3. Enruta al agente RAG correcto.
    4. Retorna la respuesta con metadatos.

    Args:
        query:          Pregunta del usuario.
        agent_map:      Dict {"hr_agent": chain, "tech_agent": chain, "finance_agent": chain}.
        llm_router:     ChatOpenAI con temperature=0.
        get_handler_fn: Callable(trace_name, user_id) → CallbackHandler de Langfuse.
        session_id:     ID de sesión para agrupar traces en Langfuse.

    Returns:
        dict: {query, agent, agent_label, answer, session_id}
    """
    handler = get_handler_fn(
        trace_name="multi-agent-query",
        user_id=session_id,
    )

    agent_name = classify_intent(query, llm_router, handler)
    agent_label = AGENT_LABELS.get(agent_name, agent_name)

    selected_chain = agent_map[agent_name]
    answer = selected_chain.invoke(
        query,
        config={"callbacks": [handler]},
    )

    handler.flush()

    return {
        "query": query,
        "agent": agent_name,
        "agent_label": agent_label,
        "answer": answer,
        "session_id": session_id,
    }
