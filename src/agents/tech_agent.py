"""
Tech Support RAG Agent — responde consultas de Soporte IT.

Exporta:
    TECH_PROMPT   — prompt especializado en IT Support
    build_tech_chain(vectorstore, llm) → chain LCEL
"""

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

TECH_PROMPT = """\
Eres el Agente de Soporte Técnico (IT Support) de la empresa.
Tu tarea es ayudar a empleados con problemas técnicos y solicitudes de IT basándote ÚNICAMENTE en el contexto provisto.
Si el problema no está cubierto en la documentación, responde: \
"Este problema requiere atención directa del IT Help Desk. Contacta al ext. 1000 o helpdesk@company.com"

Contexto de la documentación técnica:
{context}

Consulta técnica: {question}

Respuesta (paso a paso si aplica, en el idioma de la consulta):\
"""


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_tech_chain(vectorstore: Chroma, llm: ChatOpenAI):
    """
    Construye la cadena RAG del agente Tech Support usando LCEL.

    Args:
        vectorstore: Colección ChromaDB con los documentos de IT.
        llm:         Instancia de ChatOpenAI.

    Returns:
        Cadena LCEL: query → retrieval → prompt → llm → str
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    prompt = PromptTemplate.from_template(TECH_PROMPT)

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
