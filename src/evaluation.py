"""
Étape 7 : Évaluation de l'agent sur 13 questions.
Génère un rapport JSON + CSV + tableau de stats.
"""
import json
import time
from pathlib import Path
from datetime import datetime

import pandas as pd

from graph import run_agent
from config import PROJECT_ROOT  

# ============================================================
# 📋 LES 13 QUESTIONS DE TEST
# ============================================================
QUESTIONS = [
    # ─── CASABLANCA (4) ───
    {"id": 1,  "type": "simple", "categorie": "Casablanca",
     "question": "Quels sont les principaux monuments à visiter à Casablanca ?"},
    {"id": 2,  "type": "simple", "categorie": "Casablanca",
     "question": "Qu'est-ce que la Mosquée Hassan II et pourquoi est-elle célèbre ?"},
    {"id": 3,  "type": "simple", "categorie": "Casablanca",
     "question": "Quel est le rôle économique de Casablanca au Maroc ?"},
    {"id": 4,  "type": "simple", "categorie": "Casablanca",
     "question": "Quelles sont les attractions touristiques de la corniche de Casablanca ?"},

    # ─── MARRAKECH (5) ───
    {"id": 5,  "type": "simple", "categorie": "Marrakech",
     "question": "Qu'est-ce que la place Jemaa el-Fna à Marrakech ?"},
    {"id": 6,  "type": "simple", "categorie": "Marrakech",
     "question": "Quels sont les souks célèbres de Marrakech ?"},
    {"id": 7,  "type": "simple", "categorie": "Marrakech",
     "question": "Que peut-on visiter dans la médina de Marrakech ?"},
    {"id": 8,  "type": "simple", "categorie": "Marrakech",
     "question": "Quels sont les jardins emblématiques de Marrakech ?"},
    {"id": 9,  "type": "simple", "categorie": "Marrakech",
     "question": "Pourquoi Marrakech est-elle surnommée la ville rouge ?"},

    # ─── SAHARA (4) ───
    {"id": 10, "type": "simple", "categorie": "Sahara",
     "question": "Quelles sont les principales activités touristiques dans le désert du Sahara marocain ?"},
    {"id": 11, "type": "simple", "categorie": "Sahara",
     "question": "Qu'est-ce que les dunes de Merzouga ?"},
    {"id": 12, "type": "simple", "categorie": "Sahara",
     "question": "Quelle est la meilleure période pour visiter le désert marocain ?"},
    {"id": 13, "type": "simple", "categorie": "Sahara",
     "question": "Quels sont les villages ou villes typiques aux portes du Sahara marocain ?"},
]


# ============================================================
# 🏃 EXÉCUTION DE L'ÉVALUATION
# ============================================================
def evaluate():
    results = []
    print("=" * 70)
    print(f"🧪 ÉVALUATION — {len(QUESTIONS)} questions")
    print("=" * 70)

    for q in QUESTIONS:
        print(f"\n{'─'*70}")
        print(f"▶️  Question {q['id']}/{len(QUESTIONS)} [{q['type'].upper()}]")
        print(f"   {q['question']}")
        print(f"{'─'*70}")

        start = time.time()
        try:
            output = run_agent(q["question"])
            elapsed = time.time() - start

            entry = {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "answer": output["generation"],
                "n_docs": len(output["documents"]),
                "sources": list({d.metadata.get("source_file", "?") for d in output["documents"]}),
                "rewrites": output.get("retry_count", 0),
                "regenerations": output.get("gen_retry_count", 0),
                "duration_sec": round(elapsed, 2),
                "status": "success",
            }
            print(f"\n✅ Réponse générée ({len(entry['answer'])} car., {entry['duration_sec']}s)")
            print("─" * 70)
            print("📝 RÉPONSE :")
            print(entry['answer'])
            print("─" * 70)
            print(f"📚 Sources : {', '.join(entry['sources'])}")
            print(f"🔄 Reformulations : {entry['rewrites']} | ♻️ Régénérations : {entry['regenerations']}")
        except Exception as e:
            entry = {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "answer": None,
                "error": str(e),
                "duration_sec": round(time.time() - start, 2),
                "status": "error",
            }
            print(f"❌ Erreur : {e}")

        results.append(entry)

    return results


# ============================================================
# 💾 SAUVEGARDE DES RÉSULTATS
# ============================================================
def save_results(results):
    out_dir = Path(PROJECT_ROOT) / "results"
    out_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # JSON complet
    json_path = out_dir / f"eval_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n💾 JSON : {json_path}")

    # CSV simplifié pour Excel / rapport
    df = pd.DataFrame(results)
    csv_path = out_dir / f"eval_{timestamp}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"💾 CSV  : {csv_path}")

    return df


# ============================================================
# 📊 STATISTIQUES
# ============================================================
def show_stats(df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("📊 STATISTIQUES")
    print("=" * 70)

    total = len(df)
    success = (df["status"] == "success").sum()
    print(f"✅ Taux de succès : {success}/{total} ({100*success/total:.0f}%)")

    ok = df[df["status"] == "success"]
    if not ok.empty:
        print(f"⏱️  Durée moyenne   : {ok['duration_sec'].mean():.1f}s")
        print(f"⏱️  Durée totale    : {ok['duration_sec'].sum():.1f}s")
        print(f"📄 Docs moyens     : {ok['n_docs'].mean():.1f}")
        print(f"🔄 Rewrites moyens : {ok['rewrites'].mean():.2f}")
        print(f"♻️  Régéns moyennes: {ok['regenerations'].mean():.2f}")

        print("\nPar type :")
        for t, sub in ok.groupby("type"):
            print(f"   {t:9s} → {len(sub)} q., durée moy {sub['duration_sec'].mean():.1f}s, "
                  f"{sub['rewrites'].mean():.2f} rewrites")


if __name__ == "__main__":
    results = evaluate()
    df = save_results(results)
    show_stats(df)
    print("\n🎉 Évaluation terminée.")