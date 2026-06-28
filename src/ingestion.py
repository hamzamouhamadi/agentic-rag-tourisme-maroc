import os
import shutil
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from config import (
    DATA_RAW,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_pdfs(folder: str):
    """Charge tous les PDFs du dossier en documents LangChain."""
    docs = []
    pdf_files = sorted(Path(folder).glob("*.pdf"))
    print(f"📄 {len(pdf_files)} PDFs trouvés dans {folder}")

    for pdf in pdf_files:
        print(f"   → Lecture : {pdf.name}")
        loader = PyPDFLoader(str(pdf))
        pages = loader.load()
        # On ajoute le nom du fichier source dans les métadonnées
        for p in pages:
            p.metadata["source_file"] = pdf.name
        docs.extend(pages)

    print(f"✅ Total pages chargées : {len(docs)}")
    return docs


def split_documents(docs):
    """Découpe les docs en chunks de taille raisonnable."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"✂️  {len(chunks)} chunks créés (taille={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def build_vector_store(chunks, reset: bool = True):
    """Crée (ou écrase) la base Chroma persistante."""
    if reset and os.path.exists(CHROMA_PATH):
        print(f"🧹 Suppression ancienne base : {CHROMA_PATH}")
        shutil.rmtree(CHROMA_PATH)

    print(f"🧮 Génération des embeddings avec Ollama ({EMBEDDING_MODEL})...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
    )
    print(f"✅ Base vectorielle créée dans : {CHROMA_PATH}")
    print(f"   Collection : {COLLECTION_NAME}")
    return vectorstore


def main():
    print("=" * 60)
    print("🚀 INGESTION - Tourisme Maroc")
    print("=" * 60)

    docs = load_pdfs(DATA_RAW)
    if not docs:
        print("❌ Aucun PDF trouvé. Mets tes fichiers dans data/raw/")
        return

    chunks = split_documents(docs)
    build_vector_store(chunks, reset=True)

    print("\n🎉 Ingestion terminée ! Tu peux passer à l'étape suivante.")


if __name__ == "__main__":
    main()
