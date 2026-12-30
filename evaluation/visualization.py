"""Génère tableaux et figures à partir des mesures réelles, jamais de chiffres fictifs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent


def create_figures(run_dir):
    df = pd.read_csv(run_dir / "results.csv")
    if df.empty:
        raise ValueError("Aucun résultat disponible.")
    for metric in ["duration_s", "llm_calls", "input_tokens", "output_tokens",
                   "total_tokens", "quality", "accuracy", "relevance",
                   "citation_score", "hallucination", "source_coverage"]:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    # Un total absent ne doit pas être transformé en zéro.
    # Les appels dont l'usage manque ne participent pas à la moyenne des tokens.
    incomplete = df["usage_complete"].astype(str).str.lower() != "true"
    df.loc[incomplete, ["input_tokens", "output_tokens", "total_tokens"]] = float("nan")
    # Séparer essais incomplets et réponses terminées dans le tableau.
    groups = df.groupby(["group", "mode"], sort=False)
    table = groups.agg(
        n=("question_id", "count"), errors=("status", lambda s: (s == "error").sum()),
        mean_seconds=("duration_s", "mean"), mean_llm_calls=("llm_calls", "mean"),
        mean_input_tokens=("input_tokens", "mean"), mean_output_tokens=("output_tokens", "mean"),
        mean_total_tokens=("total_tokens", "mean"),
        measured_tokens_n=("total_tokens", "count"), quality_n=("quality", "count"),
        quality=("quality", "mean"), accuracy=("accuracy", "mean"),
        relevance=("relevance", "mean"), hallucination_rate=("hallucination", "mean"),
        citation_score=("citation_score", "mean"), source_coverage=("source_coverage", "mean")
    ).round(3)
    table.to_csv(run_dir / "summary.csv", encoding="utf-8-sig")
    print(table.to_string())
    for group, part in df.groupby("group"):
        for cols, filename, title in [
            (["duration_s"], "latence", "Temps moyen (secondes)"),
            (["llm_calls"], "appels", "Nombre moyen d'appels LLM"),
            (["input_tokens", "output_tokens"], "tokens", "Tokens moyens entrée / sortie"),
            (["quality", "accuracy", "relevance", "citation_score"], "qualite", "Évaluation manuelle (0 à 2)"),
            (["hallucination"], "hallucinations", "Proportion de réponses avec hallucination"),
            (["source_coverage"], "couverture_sources", "Couverture des outils attendus")
        ]:
            values = part.groupby("mode")[cols].mean().dropna(how="all")
            if values.empty:
                continue
            ax = values.plot.bar(rot=10, figsize=(8, 4.5), title=title, grid=True)
            if filename == "qualite":
                ax.set_ylim(0, 2.2)
            if filename in ("hallucinations", "couverture_sources"):
                ax.set_ylim(0, 1.1)
            ax.set_xlabel("")
            plt.tight_layout()
            plt.savefig(run_dir / f"{group}_{filename}.png", dpi=160)
            plt.close()
    print("Tableaux et graphiques :", run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Dossier de résultats (sinon dernier dossier).")
    args = parser.parse_args()
    folders = sorted(p for p in (ROOT / "results").glob("*") if (p / "results.csv").exists())
    if not args.run and not folders:
        raise SystemExit("Exécuter evaluation.benchmark d'abord.")
    create_figures(Path(args.run) if args.run else folders[-1])
