"""Relance les questions historiques et mesure l'apport des nouvelles sources."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from agentic.agent import run_agent, DOC_MODE, MULTI_MODE
from agentic.classic import run_classic
from agentic.config import MODEL_NAME, NUM_CTX, NUM_PREDICT, KEEP_ALIVE
from src.retriever import search_chunks
import ollama

ROOT = Path(__file__).resolve().parent
FIELDS = ["question_id", "group", "mode", "question", "expected", "answer",
          "status", "duration_s", "llm_calls", "input_tokens", "output_tokens",
          "total_tokens", "usage_complete", "missing_usage_calls",
          "llm_duration_s", "tool_calls", "tools_used", "expected_tools", "source_coverage",
          "quality", "accuracy", "relevance", "citation_score", "hallucination",
          "notes"]


def run(quick=False, warmup=True, document_only=False):
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    if document_only:
        questions = [q for q in questions if q["group"] == "documents"]
    if quick:
        questions = [q for q in questions if q["id"] in {"T1", "M4"}]
    run_dir = ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    # Même modèle, même corpus, même top-k, questions indépendantes, température 0.
    # Préchauffage non compté : évite de pénaliser arbitrairement le premier mode.
    if warmup:
        search_chunks("What is AI?")
        ollama.chat(model=MODEL_NAME, messages=[{"role":"user","content":"Reply OK"}],
                    options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}, keep_alive=KEEP_ALIVE)
    with (run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as f, \
         (run_dir / "traces.jsonl").open("w", encoding="utf-8") as trace_file:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, q in enumerate(questions):
            # T1-T5 : sources PDF identiques. M1-M4 : mesures avec et sans SQL/Web.
            modes = ["classic", DOC_MODE] if q["group"] == "documents" else [DOC_MODE, MULTI_MODE]
            if i % 2:
                modes.reverse()
            for mode in modes:
                print(f"{q['id']} — {mode}", flush=True)
                result = (run_classic(q["question"]) if mode == "classic"
                          else run_agent(q["question"], mode))
                m = result["metrics"]
                used = {t["tool"] for t in result["traces"] if t["status"] == "success"}
                expected_tools = set(q.get("tools", []))
                row = {"question_id": q["id"], "group": q["group"], "mode": mode,
                       "question": q["question"], "expected": q["expected"],
                       "answer": result["answer"], "status": result["status"],
                       "tools_used": ", ".join(sorted(used)),
                       "expected_tools": ", ".join(sorted(expected_tools)),
                       "source_coverage": (len(used & expected_tools) / len(expected_tools)
                                           if expected_tools else ""),
                       **{k: m.get(k) for k in FIELDS if k in m}}
                # Les 5 colonnes qualitatives restent volontairement vides.
                writer.writerow(row)
                f.flush()
                trace_file.write(json.dumps({"id": q["id"], "mode": mode, **result},
                                            ensure_ascii=False) + "\n")
                trace_file.flush()
                print(f"  {result['status']} | {m['duration_s']} s | {m['llm_calls']} LLM", flush=True)
    print("Résultats :", run_dir)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Deux questions seulement (essai).")
    parser.add_argument("--documents-only", action="store_true", help="Comparaison sur les PDF uniquement.")
    parser.add_argument("--no-warmup", action="store_true", help="Ne pas préchauffer Ollama.")
    args = parser.parse_args()
    run(args.quick, not args.no_warmup, args.documents_only)
