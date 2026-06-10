from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():

    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )


def build_vector_store(chunks):

    embeddings = get_embedding_model()

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    vector_db.save_local("faiss_index")

    return vector_db


def load_vector_store():

    embeddings = get_embedding_model()

    return FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )