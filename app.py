from fastapi import FastAPI

from models.request_models import (
    ResearchRequest
)

from ingestion.loader import (
    load_documents
)

from ingestion.chunker import (
    create_chunks
)

from ingestion.vectorstore import (
    build_vector_store
)

from retrieval.sparse import (
    BM25Retriever
)

from agents.orchestrator import (
    AgentOrchestrator
)

app = FastAPI(
    title="Agentic RAG Research Assistant"
)

print(
    "Loading documents..."
)

documents = load_documents(
    "data"
)

print(
    f"Loaded {len(documents)} documents"
)

chunks = create_chunks(
    documents
)

print(
    f"Created {len(chunks)} chunks"
)

build_vector_store(
    chunks
)

bm25_retriever = BM25Retriever(
    chunks
)

orchestrator = AgentOrchestrator(
    bm25_retriever
)


@app.get("/")
def root():

    return {
        "message":
        "Agentic RAG Research Assistant Running"
    }


@app.post(
    "/research-agent"
)
def research_agent(
    request: ResearchRequest
):

    result = (
        orchestrator.process_query(
            query=request.query,
            persona=request.persona,
            deep_search=request.deep_search
        )
    )

    return {
        "session_id":
            request.session_id,

        "query_type":
            result["query_type"],

        "original_query":
            result["original_query"],

        "rewritten_query":
            result["rewritten_query"],

        "deep_search_used":
            result["deep_search_used"],

        "retrieval_attempts":
            result["retrieval_attempts"],

        "retrieval_sufficient":
            result[
                "retrieval_sufficient"
            ],

        "confidence_score":
            result["confidence_score"],

        "used_chunks":
            result["used_chunks"],

        "answer":
            result["answer"]
    }