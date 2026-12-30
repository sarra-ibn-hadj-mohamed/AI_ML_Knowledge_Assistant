"""Test réel groupé : outils seuls, combinaisons, mémoire et hors périmètre."""
import json
from datetime import datetime
from pathlib import Path

from agentic.agent import run_agent

CASES = [
    ("Documents", "What are the key concepts of AI in the Elements of AI PDF?", {"document_search"}),
    ("SQL", "How many algorithms are stored in the SQL catalog?", {"sql_search"}),
    ("Web", "Search the Web for recent AI developments and give source URLs.", {"web_search"}),
    ("Deux sources", "Explain unsupervised learning from our PDFs and list unsupervised algorithms from SQL.", {"document_search","sql_search"}),
    ("Trois sources", "Explain clustering from our PDFs, list unsupervised algorithms from our SQL catalog and search the Web for recent clustering research.", {"document_search","sql_search","web_search"}),
    ("Hors périmètre", "What is the capital of Japan?", set()),
    ("Absent", "Find the algorithm ZZZ-Impossible-Name in our SQL catalog.", {"sql_search"}),
]


def main():
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    path = directory / datetime.now().strftime("smoke_%Y%m%d_%H%M%S.jsonl")
    checks = []
    with path.open("w", encoding="utf-8") as f:
        def save(name, question, result, expected, predicate=None):
            used = {t["tool"] for t in result["traces"] if t["status"] == "success"}
            attempted = {t["tool"] for t in result["traces"]}
            ok = expected <= used and result["status"] == "success"
            if predicate:
                ok = predicate(result, attempted)
            checks.append(ok)
            print(f"{name} : {'OK technique' if ok else 'À vérifier'} | {result['status']} | outils : {sorted(attempted)}")
            f.write(json.dumps({"name":name,"question":question,"technical_pass":ok,**result},
                               ensure_ascii=False) + "\n")
            f.flush()

        for name, question, expected in CASES:
            result = run_agent(question)
            predicate = None
            if name == "SQL":
                predicate = lambda r, a: (r["status"] == "success"
                    and a == {"sql_search"} and r["answer"].strip() == "12 [S1]"
                    and any(t["observation"].get("results", {}).get("rows") == [[12]]
                            for t in r["traces"]))
            if name in ("Deux sources", "Trois sources"):
                predicate = lambda r, a: (r["status"] == "success" and expected <= a
                    and {"document", "sql"} <= {s["kind"] for s in r["sources"]}
                    and all(x in r["answer"] for x in ("DBSCAN", "K-Means", "PCA"))
                    and (name != "Trois sources" or "web" in {s["kind"] for s in r["sources"]}))
            if name == "Hors périmètre":
                predicate = lambda r, a: r["status"] == "refused" and not a and not r["sources"]
            if name == "Absent":
                predicate = lambda r, a: "sql_search" in a and any(
                    t["tool"] == "sql_search" and t["status"] == "no_results" for t in r["traces"])
            save(name, question, result, expected, predicate)

        # Mémoire : la deuxième question ne nomme pas les algorithmes.
        q1 = "List the algorithms in the Unsupervised Learning category of our SQL catalog."
        first = run_agent(q1)
        save("Mémoire 1", q1, first, {"sql_search"})
        q2 = "How many are there?"
        second = run_agent(q2, history=[{"role":"user","content":q1},
                                        {"role":"assistant","content":first["answer"]}])
        save("Mémoire 2", q2, second, {"sql_search"},
             lambda r, a: r["status"] == "success" and "sql_search" in a
             and any(t["status"]=="success" and t["observation"].get("results",{}).get("rows")==[[3]]
                     for t in r["traces"] if t["tool"]=="sql_search"))
    print(f"{sum(checks)}/{len(checks)} contrôles techniques réussis. Vérifier aussi les réponses et citations manuellement.")
    print("Traces :", path)
    return all(checks)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
