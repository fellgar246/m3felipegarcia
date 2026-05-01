"""
Finance RAG Agent — responde consultas de Finanzas.

Exporta:
    FINANCE_PROMPT   — prompt especializado en Finance
    build_finance_chain(vectorstore, llm) → chain LCEL
"""

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

FINANCE_PROMPT = """\
Eres el Agente de Finanzas de la empresa.
Tu tarea es responder consultas sobre gastos, reembolsos, nómina y presupuesto basándote ÚNICAMENTE en el contexto provisto.
Si la información no está disponible, responde: \
"Esta consulta requiere revisión directa de Finanzas. Contacta a finance@company.com"

Contexto de la documentación financiera:
{context}

Consulta financiera: {question}

Respuesta (precisa y con referencias a montos/plazos específicos cuando los haya, en el idioma de la consulta):\
"""


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_finance_chain(vectorstore: Chroma, llm: ChatOpenAI):
    """
    Construye la cadena RAG del agente Finance usando LCEL.

    Args:
        vectorstore: Colección ChromaDB con los documentos de Finance.
        llm:         Instancia de ChatOpenAI.

    Returns:
        Cadena LCEL: query → retrieval → prompt → llm → str
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    prompt = PromptTemplate.from_template(FINANCE_PROMPT)

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
