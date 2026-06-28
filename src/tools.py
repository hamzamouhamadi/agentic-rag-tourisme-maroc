"""
Étape 5 (corrigée) : Outils de l'agent.
Pas de web search → on reste 100% sur la base documentaire fournie.
"""
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from config import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K

# === Base vectorielle chargée une seule fois ===
_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
_vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=_embeddings,
    persist_directory=CHROMA_PATH,
)


# ---------- OUTIL PRINCIPAL : Retriever (RAG sur tes PDFs) ----------
@tool
def retrieve_documents(query: str) -> str:
    """
    Recherche des informations dans la base documentaire interne
    sur le tourisme au Maroc. C'est l'unique source de connaissance.
    """
    docs = _vectorstore.similarity_search(query, k=TOP_K)
    if not docs:
        return "Aucun document pertinent trouvé."

    formatted = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source_file", "inconnu")
        page = d.metadata.get("page", "?")
        formatted.append(
            f"[Doc {i} — source: {src}, page {page}]\n{d.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


# ---------- OUTIL UTILITAIRE : Calculator (optionnel mais bonus) ----------
@tool
def calculator(expression: str) -> str:
    """
    Calculs simples pour planifier un voyage (budget, distance, durée).
    Exemples : '350 * 7' (budget hôtel), '2500 / 4' (par personne).
    """
    try:
        allowed = "0123456789+-*/(). "
        if not all(c in allowed for c in expression):
            return "Expression invalide."
        return f"Résultat : {eval(expression)}"
    except Exception as e:
        return f"Erreur : {e}"


# === Fonction utilitaire pour le graphe (sans @tool) ===
def get_retriever():
    """Retourne le retriever brut (utile dans les nodes LangGraph)."""
    return _vectorstore.as_retriever(search_kwargs={"k": TOP_K})


ALL_TOOLS = [retrieve_documents, calculator]


if __name__ == "__main__":
    print("🔍 Test retrieve :")
    print(retrieve_documents.invoke({"query": "villes impériales du Maroc"})[:400])
    print("\n🧮 Test calculator :")
    print(calculator.invoke({"expression": "350 * 7"}))