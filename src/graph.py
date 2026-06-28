"""
Étape 6 : Le graphe LangGraph (Agentic RAG).
- État partagé entre les nœuds
- Nœuds : rewrite, retrieve, grade, generate, check_hallucination
- Edges conditionnels : boucles de raisonnement
"""
from typing import Annotated, List, Literal
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from llms import get_llm
from tools import get_retriever

# ============================================================
# 1) DÉFINITION DE L'ÉTAT (la mémoire qui circule entre les nœuds)
# ============================================================
class AgentState(TypedDict):
    """État partagé entre tous les nœuds du graphe."""
    messages: Annotated[List[BaseMessage], add_messages]  # historique conversation
    question: str                  # question originale
    rewritten_query: str           # question reformulée
    documents: List[Document]      # docs récupérés
    generation: str                # réponse générée
    docs_relevant: bool            # résultat du grader
    hallucination: bool            # résultat du check
    retry_count: int               # compteur boucle retrieval
    gen_retry_count: int           # compteur boucle génération


# ============================================================
# 2) INITIALISATION DES OUTILS
# ============================================================
llm = get_llm(prefer_groq=False, temperature=0)
retriever = get_retriever()


# ============================================================
# 3) NŒUDS DU GRAPHE
# ============================================================

# --- Nœud A : Rewrite Query ---
def rewrite_query(state: AgentState) -> AgentState:
    """Reformule la question pour optimiser la recherche vectorielle."""
    print("\n🔄 [Nœud: rewrite_query]")
    question = state["question"]

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Tu es un assistant qui reformule des questions pour optimiser "
         "la recherche dans une base documentaire sur le tourisme au Maroc. "
         "Garde le sens, mais utilise des mots-clés précis. "
         "Réponds UNIQUEMENT avec la question reformulée, rien d'autre."),
        ("human", "Question : {question}")
    ])
    chain = prompt | llm | StrOutputParser()
    rewritten = chain.invoke({"question": question}).strip()
    print(f"   Original  : {question}")
    print(f"   Reformulé : {rewritten}")

    return {"rewritten_query": rewritten}


# --- Nœud B : Retrieve ---
def retrieve(state: AgentState) -> AgentState:
    """Cherche les docs dans Chroma."""
    print("\n🔍 [Nœud: retrieve]")
    query = state["rewritten_query"] or state["question"]
    docs = retriever.invoke(query)
    print(f"   {len(docs)} documents récupérés")
    for i, d in enumerate(docs[:2], 1):
        src = d.metadata.get("source_file", "?")
        print(f"   - Doc {i}: {src}")
    return {"documents": docs}


# --- Nœud C : Grade Documents ---
def grade_documents(state: AgentState) -> AgentState:
    """Évalue si les docs sont pertinents pour la question."""
    print("\n📊 [Nœud: grade_documents]")
    question = state["question"]
    docs = state["documents"]

    if not docs:
        print("   ❌ Aucun document → non pertinent")
        return {"docs_relevant": False}

    # On donne les 3 premiers extraits au LLM pour qu'il juge
    context = "\n\n".join([d.page_content[:300] for d in docs[:3]])

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Tu évalues la pertinence de documents par rapport à une question. "
         "Réponds STRICTEMENT par 'oui' ou 'non' :\n"
         "- 'oui' si les documents contiennent des infos utiles pour répondre.\n"
         "- 'non' sinon."),
        ("human",
         "Question : {question}\n\nDocuments :\n{context}\n\nPertinent ? (oui/non)")
    ])
    chain = prompt | llm | StrOutputParser()
    verdict = chain.invoke({"question": question, "context": context}).strip().lower()
    relevant = verdict.startswith("oui")
    print(f"   Verdict LLM : {verdict[:20]} → {'✅ pertinent' if relevant else '❌ non pertinent'}")

    return {"docs_relevant": relevant}


# --- Nœud D : Generate ---
def generate(state: AgentState) -> AgentState:
    """Génère la réponse finale à partir des documents."""
    print("\n✍️  [Nœud: generate]")
    question = state["question"]
    docs = state["documents"]

    context = "\n\n".join([
        f"[Source: {d.metadata.get('source_file', '?')}, page {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    ])

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Tu es un expert du tourisme au Maroc. "
         "Réponds à la question en t'appuyant UNIQUEMENT sur les documents fournis. "
         "Cite tes sources (nom du fichier + page). "
         "Si l'information n'est pas dans les documents, dis-le clairement."),
        ("human", "Documents :\n{context}\n\nQuestion : {question}")
    ])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    print(f"   Réponse générée ({len(answer)} caractères)")

    return {"generation": answer}


# --- Nœud E : Check Hallucination ---
def check_hallucination(state: AgentState) -> AgentState:
    """Vérifie que la réponse est bien fondée sur les docs."""
    print("\n🔬 [Nœud: check_hallucination]")
    generation = state["generation"]
    docs = state["documents"]

    context = "\n\n".join([d.page_content[:400] for d in docs[:3]])

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Tu vérifies si une réponse est bien fondée sur des documents. "
         "Réponds STRICTEMENT par 'oui' (la réponse est fondée) ou 'non' (hallucination)."),
        ("human",
         "Documents :\n{context}\n\nRéponse :\n{generation}\n\nFondée ? (oui/non)")
    ])
    chain = prompt | llm | StrOutputParser()
    verdict = chain.invoke({"context": context, "generation": generation}).strip().lower()
    hallucination = not verdict.startswith("oui")
    print(f"   Verdict : {verdict[:20]} → {'❌ hallucination' if hallucination else '✅ fondée'}")

    return {"hallucination": hallucination}


# ============================================================
# 4) EDGES CONDITIONNELS (la prise de décision)
# ============================================================

def route_after_grading(state: AgentState) -> Literal["generate", "rewrite_query", "generate_no_context"]:
    """Si docs pertinents → generate, sinon → reformule (max 2x), sinon → réponse honnête."""
    retry = state.get("retry_count", 0)

    if state["docs_relevant"]:
        return "generate"
    elif retry < 2:
        return "rewrite_query"
    else:
        # On a épuisé les tentatives → on génère quand même avec ce qu'on a
        return "generate"


def route_after_hallucination(state: AgentState) -> Literal["end", "generate"]:
    """Si fondée → END, sinon re-génère (max 1x)."""
    gen_retry = state.get("gen_retry_count", 0)

    if not state["hallucination"]:
        return "end"
    elif gen_retry < 1:
        return "generate"
    else:
        return "end"  # on accepte quand même pour ne pas boucler à l'infini


# --- Wrappers pour incrémenter les compteurs ---
def rewrite_query_with_counter(state: AgentState) -> AgentState:
    result = rewrite_query(state)
    result["retry_count"] = state.get("retry_count", 0) + 1
    return result


def generate_with_counter(state: AgentState) -> AgentState:
    result = generate(state)
    result["gen_retry_count"] = state.get("gen_retry_count", 0) + 1
    return result


# ============================================================
# 5) CONSTRUCTION DU GRAPHE
# ============================================================
def build_graph():
    workflow = StateGraph(AgentState)

    # Ajout des nœuds
    workflow.add_node("rewrite_query", rewrite_query_with_counter)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate_with_counter)
    workflow.add_node("check_hallucination", check_hallucination)

    # Edges
    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # Conditional edge après grading
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )

    workflow.add_edge("generate", "check_hallucination")

    # Conditional edge après check
    workflow.add_conditional_edges(
        "check_hallucination",
        route_after_hallucination,
        {
            "end": END,
            "generate": "generate",
        },
    )

    return workflow.compile()


# ============================================================
# 6) FONCTION PRINCIPALE — interface simple pour tester
# ============================================================
def run_agent(question: str) -> dict:
    """Lance l'agent sur une question et retourne le résultat complet."""
    graph = build_graph()
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "rewritten_query": "",
        "documents": [],
        "generation": "",
        "docs_relevant": False,
        "hallucination": False,
        "retry_count": 0,
        "gen_retry_count": 0,
    }
    final = graph.invoke(initial_state)
    return final


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 AGENTIC RAG — Tourisme Maroc")
    print("=" * 60)

    question = "Lister 5 sites touristiques de la ville Marrakech ?"
    print(f"\n❓ Question : {question}")

    result = run_agent(question)

    print("\n" + "=" * 60)
    print("📝 RÉPONSE FINALE :")
    print("=" * 60)
    print(result["generation"])
    print("\n📊 Stats :")
    print(f"   - Docs récupérés : {len(result['documents'])}")
    print(f"   - Retries retrieval : {result['retry_count']}")
    print(f"   - Retries génération : {result['gen_retry_count']}")