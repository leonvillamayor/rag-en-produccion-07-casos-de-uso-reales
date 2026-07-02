"""
RAG para Legal & Compliance — Episodio 7: Casos de uso reales
Curso: RAG en producción (nivel advanced)

Patrón clave: citaciones obligatorias + verificación de grounding.
En legal no basta con "alucinación reducida"; necesitamos CITAS
verificables que un abogado pueda abrir y validar.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Iterable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -----------------------------------------------------------------------------
# 1. Corpus de ejemplo: fragmentos de regulación/jurisprudencia (ficticios pero
#    realistas). En producción, esto vendría de PDFs etiquetados por tu equipo
#    legal, con metadatos curados.
# -----------------------------------------------------------------------------
RAW_DOCS: list[dict] = [
    {
        "id": "GDPR-Art-17",
        "source": "Reglamento (UE) 2016/679, Art. 17",
        "jurisdiction": "EU",
        "date": "2016-04-27",
        "type": "regulation",
        "text": (
            "El interesado tendrá derecho a obtener sin dilación indebida del "
            "responsable del tratamiento la supresión de los datos personales "
            "que le conciernan ('derecho al olvido'). El responsable del "
            "tratamiento estará obligado a suprimir sin dilación indebida los "
            "datos personales cuando concurra alguna de las circunstancias "
            "siguientes: (a) los datos personales ya no sean necesarios en "
            "relación con los fines para los que fueron recogidos."
        ),
    },
    {
        "id": "GDPR-Art-32",
        "source": "Reglamento (UE) 2016/679, Art. 32",
        "jurisdiction": "EU",
        "date": "2016-04-27",
        "type": "regulation",
        "text": (
            "Teniendo en cuenta el estado de la técnica, los costes de "
            "aplicación, y la naturaleza, el alcance, el contexto y los "
            "fines del tratamiento, así como riesgos de probabilidad y "
            "gravedad variables para los derechos y libertades de las "
            "personas físicas, el responsable y el encargado del tratamiento "
            "aplicarán medidas técnicas y organizativas apropiadas para "
            "garantizar un nivel de seguridad adecuado al riesgo."
        ),
    },
    {
        "id": "STC-76-2019",
        "source": "STC 76/2019, de 22 de mayo (Tribunal Constitucional, España)",
        "jurisdiction": "ES",
        "date": "2019-05-22",
        "type": "jurisprudence",
        "text": (
            "El derecho a la protección de datos personales (art. 18.4 CE) "
            "exige que el tratamiento de los datos se limite a aquella "
            "información que sea necesaria para el cumplimiento de la "
            "finalidad legitimadora, principio de minimización (art. 5.1.c "
            "RGPD). La recogida excesiva de datos no justificada en la "
            "finalidad del tratamiento vulnera dicho derecho fundamental."
        ),
    },
    {
        "id": "LOPDGDD-Art-5",
        "source": "LOPDGDD (Ley Orgánica 3/2018), Art. 5",
        "jurisdiction": "ES",
        "date": "2018-12-05",
        "type": "regulation",
        "text": (
            "Los responsables y encargados del tratamiento, así como todas "
            "las personas que intervengan en cualquier fase del tratamiento, "
            "están sujetas al deber de confidencialidad. La obligación de "
            "confidencialidad se mantendrá incluso después de finalizada la "
            "relación con el titular o responsable del tratamiento."
        ),
    },
]


def build_corpus() -> list[Document]:
    """Convierte el corpus crudo en Documents con metadatos estructurados.
    Los metadatos viajan con cada chunk y son la base de la citación.
    """
    docs: list[Document] = []
    for d in RAW_DOCS:
        docs.append(
            Document(
                page_content=d["text"],
                metadata={
                    "doc_id": d["id"],
                    "source": d["source"],
                    "jurisdiction": d["jurisdiction"],
                    "date": d["date"],
                    "type": d["type"],
                },
            )
        )
    return docs


# -----------------------------------------------------------------------------
# 2. Indexación con metadatos. En producción, sustituye DeterministicFakeEmbedding
#    por un embedder real (OpenAI, Cohere, BGE, etc.) y FAISS por un store
#    persistente (Qdrant, pgvector, etc.).
# -----------------------------------------------------------------------------
def build_retriever(k: int = 3):
    docs = build_corpus()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = DeterministicFakeEmbedding(size=384)
    vectordb = FAISS.from_documents(chunks, embeddings)
    return vectordb.as_retriever(search_kwargs={"k": k}), vectordb


# -----------------------------------------------------------------------------
# 3. Plantilla de prompt que FUERZA el formato de citación. En legal, una
#    respuesta sin cita es una respuesta inutilizable.
# -----------------------------------------------------------------------------
SYSTEM_PROMPT = """Eres un asistente jurídico de apoyo a la investigación. NO
eres abogado ni sustituyes el criterio profesional.

REGLAS ESTRICTAS:
1. Responde SOLO usando información presente en el CONTEXTO.
2. CADA afirmación material debe ir seguida de una cita entre corchetes
   con el formato [doc_id], por ejemplo [GDPR-Art-17].
3. Si el contexto no contiene información suficiente, responde
   EXACTAMENTE: "No encuentro respaldo suficiente en el corpus para
   responder con rigor. Recomiendo consulta manual a las fuentes citadas."
4. No inventes artículos, leyes, sentencias ni fechas.
5. Si hay conflicto entre fuentes (p.ej. UE vs nacional), señálalo.

CONTEXTO (cada fragmento tiene su doc_id):
{context}
"""

USER_TEMPLATE = "Pregunta: {question}"

prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", USER_TEMPLATE)]
)


def format_context(docs: Iterable[Document]) -> str:
    return "\n\n".join(
        f"[doc_id={d.metadata['doc_id']} | {d.metadata['source']}]\n{d.page_content}"
        for d in docs
    )


# -----------------------------------------------------------------------------
# 4. Validación post-generación: una respuesta sin citas o con citas que no
#    apuntan a un doc_id del contexto es una alucinación. La rechazamos.
# -----------------------------------------------------------------------------
@dataclass
class GroundedAnswer:
    answer: str
    citations: list[str]
    sources: list[dict]
    grounded: bool
    refusal: bool
    warnings: list[str] = field(default_factory=list)


CITE_RE = re.compile(r"\[([A-Za-z0-9\-_.]+)\]")


def validate_answer(
    raw: str,
    retrieved_docs: list[Document],
) -> GroundedAnswer:
    valid_ids = {d.metadata["doc_id"] for d in retrieved_docs}
    cited_ids = CITE_RE.findall(raw)

    warnings: list[str] = []
    unknown = [c for c in cited_ids if c not in valid_ids]
    for c in unknown:
        warnings.append(f"Cita inválida (no está en el contexto recuperado): [{c}]")

    refusal = raw.strip().startswith("No encuentro respaldo suficiente")
    grounded = not unknown  # toda cita debe corresponderse con un chunk real

    sources = [
        {
            "doc_id": d.metadata["doc_id"],
            "source": d.metadata["source"],
            "jurisdiction": d.metadata["jurisdiction"],
            "date": d.metadata["date"],
            "type": d.metadata["type"],
        }
        for d in retrieved_docs
        if d.metadata["doc_id"] in cited_ids
    ]

    return GroundedAnswer(
        answer=raw,
        citations=sorted(set(cited_ids)),
        sources=sources,
        grounded=grounded,
        refusal=refusal,
        warnings=warnings,
    )


# -----------------------------------------------------------------------------
# 5. Cadena RAG completa. Usamos un FakeListChatModel para que el ejemplo sea
#    ejecutable sin claves de API; en producción sustitúyelo por tu LLM y
#    mantén el resto idéntico.
# -----------------------------------------------------------------------------
def build_chain(retriever):
    # Respuestas simuladas: una "buena" con citas y una "abstención" correcta.
    fake_llm = FakeListChatModel(
        responses=[
            # Caso 1: pregunta con respuesta en el corpus
            (
                "El derecho al olvido permite al interesado exigir la supresión "
                "de sus datos cuando estos ya no son necesarios para la finalidad "
                "para la que fueron recogidos [GDPR-Art-17]. El Tribunal "
                "Constitucional español ha aplicado el principio de "
                "minimización en la STC 76/2019 [STC-76-2019]."
            ),
            # Caso 2: pregunta sin cobertura suficiente
            (
                "No encuentro respaldo suficiente en el corpus para responder "
                "con rigor. Recomiendo consulta manual a las fuentes citadas."
            ),
        ]
    )

    def retrieve(question: str) -> list[Document]:
        return retriever.invoke(question)

    chain = (
        {
            "context": lambda q: format_context(retrieve(q)),
            "question": RunnablePassthrough(),
        }
        | prompt
        | fake_llm
    )
    return chain, retrieve


# -----------------------------------------------------------------------------
# 6. Demo end-to-end. Imprime la respuesta, las citas extraídas, las fuentes
#    estructuradas y un veredicto de grounding.
# -----------------------------------------------------------------------------
def main() -> None:
    retriever, _vectordb = build_retriever(k=3)
    chain, retrieve = build_chain(retriever)

    questions = [
        "¿En qué casos puedo ejercer el derecho al olvido según el RGPD?",
        "¿Cuál es la sanción por filtrar datos en una empresa española?",  # fuera de corpus
    ]

    for i, q in enumerate(questions):
        docs = retrieve(q)
        raw = chain.invoke(q).content if hasattr(chain.invoke(q), "content") else chain.invoke(q)
        # FakeListChatModel devuelve AIMessage; extraemos el texto
        raw_text = getattr(raw, "content", str(raw))

        result = validate_answer(raw_text, docs)
        print(f"\n{'=' * 72}\nPREGUNTA {i + 1}: {q}\n{'=' * 72}")
        print("RESPUESTA:\n", result.answer)
        print("\nCITAS EXTRAÍDAS:", result.citations)
        print("FUENTES RECUPERADAS:")
        for s in result.sources:
            print(f"  - {s['doc_id']} | {s['source']} ({s['jurisdiction']}, {s['date']})")
        print(f"\nGROUNDED: {result.grounded} | REFUSAL: {result.refusal}")
        if result.warnings:
            print("WARNINGS:", result.warnings)


if __name__ == "__main__":
    # Sin claves hardcodeadas: si en producción quieres usar OpenAI u otro
    # proveedor, lee OPENAI_API_KEY del entorno con os.getenv().
    main()