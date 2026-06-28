"""
Étape 4 : Initialisation des LLMs.
- Groq : rapide, utilisé par défaut pour le raisonnement de l'agent.
- Ollama : fallback local si Groq est indisponible (pas de clé, quota, etc.).
"""
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from config import GROQ_API_KEY, GROQ_MODEL, OLLAMA_MODEL


def get_groq_llm(temperature: float = 0.0):
    """LLM principal (rapide, gratuit jusqu'à un certain quota)."""
    if not GROQ_API_KEY:
        raise ValueError("❌ GROQ_API_KEY manquante dans .env")
    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=temperature,
    )


def get_ollama_llm(temperature: float = 0.0):
    """LLM local fallback."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        temperature=temperature,
    )


def get_llm(prefer_groq: bool = True, temperature: float = 0.0):
    """
    Retourne un LLM utilisable.
    Essaye Groq d'abord ; si erreur, bascule sur Ollama.
    """
    if prefer_groq:
        try:
            llm = get_groq_llm(temperature)
            # petit ping pour vérifier que ça marche
            llm.invoke("ping")
            print("✅ LLM actif : Groq")
            return llm
        except Exception as e:
            print(f"⚠️  Groq indisponible ({e}). Bascule sur Ollama.")
    llm = get_ollama_llm(temperature)
    print("✅ LLM actif : Ollama (local)")
    return llm


if __name__ == "__main__":
    # Test rapide
    llm = get_llm()
    response = llm.invoke("Donne 1 phrase sur Marrakech.")
    print("\n🧪 Test :", response.content)