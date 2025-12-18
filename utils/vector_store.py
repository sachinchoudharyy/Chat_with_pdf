from pathlib import Path
import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Use a flat directory (Windows-safe)
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "faiss_store"


def create_and_save_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Remove old index if it exists (file or folder)
    if VECTOR_DIR.exists():
        if VECTOR_DIR.is_dir():
            shutil.rmtree(VECTOR_DIR)
        else:
            VECTOR_DIR.unlink()

    db = FAISS.from_texts(chunks, embeddings)
    db.save_local(str(VECTOR_DIR))


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.load_local(
        str(VECTOR_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )
