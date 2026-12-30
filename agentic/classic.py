"""RAG classique instrumenté, même retriever et même prompt d'origine."""
import time
from src.retriever import search_chunks, TOP_K
from src.rag_chain import build_context, PROMPT_TEMPLATE, REFUS_MESSAGE
from agentic.metrics import measure, call_llm, summary


def run_classic(question):
    started = time.perf_counter()
    sources, chunks, error = [], [], None
    status = "success"
    answer = REFUS_MESSAGE
    with measure() as usage:
        try:
            chunks = search_chunks(question, top_k=TOP_K)
            if not chunks:
                status = "insufficient"
            else:
                prompt = PROMPT_TEMPLATE.format(context=build_context(chunks), question=question)
                answer = call_llm(prompt)
                if answer.startswith(REFUS_MESSAGE):
                    status = "insufficient"
                for chunk in chunks:
                    source = {"kind": "document", "source": chunk["metadata"]["source"],
                              "page": chunk["metadata"]["page"]}
                    if source not in sources:
                        sources.append(source)
        except Exception as exc:
            status, error = "error", str(exc)
        stats = summary(usage)
    return {"status": status, "answer": answer, "sources": sources,
            "traces": [], "events": ([{"step": "error", "message": error}] if error else []),
            "chunks": chunks, "mode": "classic",
            "metrics": {**stats, "duration_s": round(time.perf_counter() - started, 3),
                        "tool_calls": int(bool(chunks))}}
