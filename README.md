# 🇲🇦 Agentic RAG — Tourisme au Maroc

> Un agent intelligent qui répond à des questions sur le tourisme marocain en s'appuyant sur une base documentaire vectorisée, avec raisonnement, auto-évaluation et boucles de retry — construit avec **LangGraph**.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-purple)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-orange)
![Groq](https://img.shields.io/badge/Groq-llama--3.3--70b-red)
![Ollama](https://img.shields.io/badge/Ollama-llama3.2--3b-black)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📖 Description

Ce projet implémente un système **Agentic RAG** (Retrieval-Augmented Generation) appliqué au domaine du **tourisme au Maroc**. Contrairement à un RAG classique qui se contente d'enchaîner *retrieve → generate*, cet agent :

- 🔄 **Reformule** les questions de l'utilisateur pour optimiser la recherche
- 🔍 **Récupère** les documents pertinents dans une base vectorielle
- 📊 **Évalue** la pertinence des documents retournés
- ✍️ **Génère** une réponse ancrée dans les sources
- 🔬 **Vérifie** que la réponse ne contient pas d'hallucinations
- ♻️ **Boucle** en cas d'échec (rewrite + retrieve, ou re-generate)

Le tout est orchestré par un **graphe LangGraph** construit manuellement (sans `create_agent`), avec un état partagé typé et des transitions conditionnelles.

---

## 🏗️ Architecture

```
        [START]
           ↓
   ┌─────────────────┐
   │  rewrite_query  │ ◄────────────┐
   └────────┬────────┘              │
            ↓                       │
   ┌─────────────────┐               │
   │     retrieve    │               │
   └────────┬────────┘               │
            ↓                       │
   ┌─────────────────┐               │
   │ grade_documents │               │
   └────────┬────────┘               │
            ↓                       │
        ┌───┴────┐                  │
        │        │                  │
    pertinent   non pertinent ──────┤ (retry < 2)
        ↓                          │
   ┌─────────────────┐               │
   │    generate     │ ◄────────────┤
   └────────┬────────┘              │
            ↓                       │
   ┌─────────────────────┐           │
   │ check_hallucination │           │
   └────────┬────────────┘           │
            ↓                       │
        ┌───┴────┐                  │
        │        │                  │
     fidèle   hallucine ───────────┘ (retry < 1)
        ↓
      [END]
```

---

## 🛠️ Stack technique

| Composant            | Technologie                  | Rôle                                       |
|----------------------|------------------------------|--------------------------------------------|
| 🧠 LLM principal      | Groq `llama-3.3-70b-versatile` | Génération finale (qualité maximale)       |
| 🤖 LLM local          | Ollama `llama3.2:3b`         | Nœuds internes + fallback                  |
| 🔢 Embeddings         | Ollama `nomic-embed-text`    | Vectorisation des chunks                   |
| 🗄️ Vector DB          | ChromaDB                     | Stockage persistant des vecteurs           |
| 🔀 Orchestration      | LangGraph                    | Graphe d'états et de nœuds                 |
| 🧰 Framework          | LangChain                    | Outils, prompts, parsers                   |
| 🐍 Langage            | Python 3.11                  | Implémentation                             |

---

## 📂 Structure du projet

```
agentic-rag-tourisme-maroc/
├── chroma_db/                  # Base vectorielle persistée (gitignored)
├── src/
    ├── data/               # 6 PDFs sur le tourisme marocain
        └── raw/              # Base vectorielle persistée (gitignored) 
│   ├── config.py               # Configuration centralisée
│   ├── ingestion.py            # Pipeline d'ingestion des PDFs
│   ├── llms.py                 # Initialisation Groq + Ollama
│   ├── tools.py                # Outils de l'agent (retrieve, calculator)
│   ├── graph.py                # 🔥 Graphe LangGraph (cœur du projet)
│   ├── evaluation.py           # Benchmark 13 questions
│   └── plot_results.py         # Graphiques d'évaluation
├── results/                    # Résultats JSON/CSV/PNG (gitignored)
├── .env.example                # Template des variables d'env
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

### Prérequis

- **Python 3.11+**
- **Ollama** installé localement → [https://ollama.com](https://ollama.com)
- **Clé API Groq** (gratuite) → [https://console.groq.com](https://console.groq.com)

### 1. Cloner le dépôt

```bash
git clone https://github.com/hamzamouhamadi/agentic-rag-tourisme-maroc.git
cd agentic-rag-tourisme-maroc
```

### 2. Créer l'environnement virtuel

```bash
# Linux / macOS
python -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger les modèles Ollama

```bash
ollama pull nomic-embed-text     # embeddings (~274 MB)
ollama pull llama3.2:3b          # LLM local (~2 GB)
```

### 5. Configurer les variables d'environnement

```bash
cp .env.example .env
# Puis édite .env et ajoute ta clé Groq
```

---

## ⚙️ Configuration

Fichier `.env` :

```env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxx
```

Paramètres modifiables dans `src/config.py` :

```python
GROQ_MODEL = "llama-3.3-70b-versatile"
OLLAMA_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4
```

---

## ▶️ Utilisation

### 1. Préparer les données

Place tes 5 PDFs sur le tourisme marocain dans `data/raw/` :

```
data/raw/
├── Brochure_Maroc_General.pdf
├── Avis-tourisme-VF.pdf
├── ... (3 autres PDFs)
```

### 2. Lancer l'ingestion (une seule fois)

```bash
cd src
python ingestion.py
```

Résultat attendu :
```
📄 5 PDFs trouvés
✂️  213 chunks créés
✅ Base vectorielle créée dans chroma_db/
🎉 Ingestion terminée !
```

### 3. Tester l'agent en mode interactif

```bash
python graph.py
```

### 4. Lancer l'évaluation sur 13 questions

```bash
python evaluation.py
```

### 5. Générer les graphiques d'évaluation

```bash
python plot_results.py
```

---

## 💬 Exemple de question / réponse

**Question :** *"Pourquoi Marrakech est-elle surnommée la ville rouge ?"*

**Logs du graphe :**
```
🔄 [Nœud: rewrite_query]
   Reformulé : "raison surnom ville rouge Marrakech architecture"

🔍 [Nœud: retrieve]
   4 documents récupérés
   - Doc 1: Brochure Maroc General.pdf
   - Doc 2: Avis-tourisme-VF.pdf

📊 [Nœud: grade_documents]
   Verdict : ✅ pertinent

✍️  [Nœud: generate]
   Réponse générée (412 caractères)

🔬 [Nœud: check_hallucination]
   Verdict : ✅ fondée
```

**Réponse finale :**
> Marrakech est surnommée la « ville rouge » en raison de la couleur ocre rouge caractéristique de ses remparts et de la majorité de ses bâtiments traditionnels, construits avec un torchis local riche en oxyde de fer.
> *[Source : Brochure Maroc General.pdf, page 8]*

---

## 🧩 Description des nœuds LangGraph

| Nœud                  | LLM utilisé   | Rôle                                             |
|-----------------------|---------------|--------------------------------------------------|
| `rewrite_query`       | Ollama (3B)   | Reformule la question pour optimiser la recherche|
| `retrieve`            | —             | Recherche par similarité dans ChromaDB           |
| `grade_documents`     | Ollama (3B)   | Auto-évaluation : les docs sont-ils pertinents ? |
| `generate`            | Groq (70B)    | Génère la réponse finale ancrée dans les docs    |
| `check_hallucination` | Ollama (3B)   | Vérifie la fidélité aux sources                  |

**Stratégie hybride** : Ollama (local, gratuit) pour les tâches simples ; Groq (cloud, rapide) uniquement pour la génération finale → optimise quota & qualité.

---

## 🧪 Évaluation

L'agent est évalué sur **13 questions simples** réparties sur 3 destinations marocaines :

| Catégorie     | Nombre de questions |
|---------------|---------------------|
| Casablanca    | 4                   |
| Marrakech     | 5                   |
| Sahara        | 4                   |
| **Total**     | **13**              |

**Métriques mesurées :**
- ✅ Taux de succès (réponse générée sans erreur)
- ⏱️ Durée moyenne par question
- 🔄 Nombre moyen de reformulations
- ♻️ Nombre moyen de régénérations
- 📚 Sources citées (traçabilité)

Les résultats sont sauvegardés dans `results/` (JSON + CSV + PNG).

---

## 🐛 Difficultés rencontrées & solutions

| Problème                              | Solution adoptée                                                         |
|---------------------------------------|--------------------------------------------------------------------------|
| Chemins relatifs cassés               | Utilisation de `Path(__file__).resolve().parent.parent` pour `PROJECT_ROOT` |
| Rate limit Groq (429 — 100k TPD)      | Stratégie hybride : Ollama pour les nœuds internes, Groq pour la génération |
| Faux positifs du `check_hallucination` | Prompt enrichi avec règles explicites (reformulation ≠ hallucination)    |
| Lenteur de Ollama sur grosses requêtes | Limitation du contexte à 4 docs × 400 caractères dans le grader          |

---

## 🚧 Roadmap

- [ ] Ajout d'une mémoire conversationnelle multi-tours
- [ ] Support OCR pour les PDFs scannés (Tesseract)
- [ ] Évaluation automatique avec **RAGAS** (faithfulness, answer relevancy)
- [ ] Interface utilisateur **Streamlit** pour la démo
- [ ] Extension à des documents en arabe et darija
- [ ] Déploiement Docker

---

## 📚 Ressources utiles

- 📘 [Documentation LangGraph](https://langchain-ai.github.io/langgraph/)
- 📘 [Documentation LangChain](https://python.langchain.com/)
- 🤖 [Groq Cloud](https://console.groq.com)
- 🦙 [Ollama](https://ollama.com)
- 🗄️ [ChromaDB](https://docs.trychroma.com/)

