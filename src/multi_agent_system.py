"""
Sistema Multi-Agent RAG — punto de entrada principal.

Inicializa todos los componentes del sistema (LLM, embeddings, vector stores,
agentes RAG) y expone una función `orchestrate()` de alto nivel lista para usar.

Uso directo:
    cd m3felipegarcia/
    python src/multi_agent_system.py --query "How many vacation days do I get?"

Uso como módulo:
    from src.multi_agent_system import orchestrate
    result = orchestrate("When is payroll processed?")
"""

from agents.orchestrator import orchestrate as _orchestrate
from agents.finance_agent import build_finance_chain
from agents.tech_agent import build_tech_chain
from agents.hr_agent import build_hr_chain
from langfuse.callback import CallbackHandler
from langfuse import Langfuse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
import os
import sys
import argparse

# Asegurar que src/ esté en el path para imports relativos
sys.path.insert(0, os.path.dirname(__file__))


load_dotenv()

# ── Validación de entorno ─────────────────────────────────────────────────────
_required_vars = [
    "OPENAI_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
]
_missing = [v for v in _required_vars if not os.getenv(v)]
if _missing:
    raise EnvironmentError(
        f"Faltan variables de entorno: {_missing}\n"
        "Copia .env.example a .env y configura tus claves."
    )

# ── Clientes principales ──────────────────────────────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
llm_router = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST"),
)


def get_langfuse_handler(trace_name: str, user_id: str = "user-001") -> CallbackHandler:
    """Crea un CallbackHandler de Langfuse para un trace específico."""
    return CallbackHandler(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST"),
        trace_name=trace_name,
        user_id=user_id,
    )


# ── Carga y vectorización de documentos ──────────────────────────────────────
def _load_and_split_docs(
    directory: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
):
    """Carga todos los .txt de un directorio y los divide en chunks."""
    loader = DirectoryLoader(
        directory,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def _build_or_load_vectorstore(
    chunks,
    persist_dir: str,
    collection_name: str,
) -> Chroma:
    """Crea o carga desde disco una colección ChromaDB."""
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        return Chroma(
            collection_name=collection_name,
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )


# ── Inicialización de vector stores (relativo a m3felipegarcia/) ──────────────
# Resolvemos el directorio raíz del proyecto (un nivel arriba de src/)
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

hr_vectorstore = _build_or_load_vectorstore(
    _load_and_split_docs(os.path.join(_root, "data", "hr_docs")),
    os.path.join(_root, "chroma_db", "hr"),
    "hr_docs",
)
tech_vectorstore = _build_or_load_vectorstore(
    _load_and_split_docs(os.path.join(_root, "data", "tech_docs")),
    os.path.join(_root, "chroma_db", "tech"),
    "tech_docs",
)
finance_vectorstore = _build_or_load_vectorstore(
    _load_and_split_docs(os.path.join(_root, "data", "finance_docs")),
    os.path.join(_root, "chroma_db", "finance"),
    "finance_docs",
)

# ── Construcción de agentes RAG ───────────────────────────────────────────────
hr_chain = build_hr_chain(hr_vectorstore, llm)
tech_chain = build_tech_chain(tech_vectorstore, llm)
finance_chain = build_finance_chain(finance_vectorstore, llm)

AGENT_MAP = {
    "hr_agent": hr_chain,
    "tech_agent": tech_chain,
    "finance_agent": finance_chain,
}


# ── API pública ───────────────────────────────────────────────────────────────
def orchestrate(query: str, session_id: str = "default-session") -> dict:
    """
    Punto de entrada principal del sistema multi-agent.

    Clasifica la consulta con tool-calling y la delega al agente RAG
    correspondiente (HR, Tech o Finance). Cada invocación genera un trace
    completo en Langfuse.

    Args:
        query:      Pregunta del usuario en lenguaje natural.
        session_id: Identificador de sesión para agrupar traces en Langfuse.

    Returns:
        dict: {query, agent, agent_label, answer, session_id}

    Example:
        >>> result = orchestrate("How many vacation days do I get?")
        >>> print(result["agent_label"], result["answer"])
    """
    return _orchestrate(
        query=query,
        agent_map=AGENT_MAP,
        llm_router=llm_router,
        get_handler_fn=get_langfuse_handler,
        session_id=session_id,
    )


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sistema Multi-Agent RAG — HR, Tech y Finance."
    )
    parser.add_argument(
        "--query", "-q",
        required=True,
        help="Consulta a procesar.",
    )
    parser.add_argument(
        "--session-id",
        default="cli-session",
        help="ID de sesión para Langfuse (default: cli-session).",
    )
    args = parser.parse_args()

    result = orchestrate(args.query, session_id=args.session_id)

    print(f"\n{'='*70}")
    print(f"Agente:   {result['agent_label']}")
    print(f"Consulta: {result['query']}")
    print(f"\nRespuesta:\n{result['answer']}")
    print(f"{'='*70}\n")

    langfuse_client.flush()
