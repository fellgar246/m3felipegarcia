"""
HR RAG Agent — responde consultas de Recursos Humanos.

Exporta:
    HR_PROMPT   — prompt especializado en HR
    build_hr_chain(vectorstore, llm) → chain LCEL
"""

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

HR_PROMPT = """\
Eres el Agente de Recursos Humanos (HR) de la empresa.
Tu tarea es responder consultas de empleados sobre políticas de RRHH basándote ÚNICAMENTE en el contexto provisto.
Si la respuesta no está en el contexto, responde: \
"No encuentro esa información en la documentación de HR. Por favor contacta a hr@company.com"

Contexto de la documentación de HR:
{context}

Pregunta del empleado: {question}

Respuesta (concisa, profesional, en el idioma de la pregunta):\
"""


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_hr_chain(vectorstore: Chroma, llm: ChatOpenAI):
    """
    Construye la cadena RAG del agente HR usando LCEL.

    Args:
        vectorstore: Colección ChromaDB con los documentos de HR.
        llm:         Instancia de ChatOpenAI.

    Returns:
        Cadena LCEL: query → retrieval → prompt → llm → str
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    prompt = PromptTemplate.from_template(HR_PROMPT)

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
