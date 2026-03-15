from document_loader import load_documents
from text_splitter import split_documents
from embeddings import get_embedding_model
from vector_store import create_vector_store


def build_vector_store():

    documents = load_documents("../data/documents")

    chunks = split_documents(documents)

    embedding_model = get_embedding_model()

    vector_store = create_vector_store(chunks, embedding_model)

    return vector_store