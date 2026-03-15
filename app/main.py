from document_loader import load_documents
from text_splitter import split_documents
from embeddings import get_embedding_model
from vector_store import create_vector_store
from retriever import retrieve_documents
from rag_pipeline import generate_answer
from langgraph_flow import build_graph


documents = load_documents("../data/documents")

chunks = split_documents(documents)

embedding_model = get_embedding_model()

vector_store = create_vector_store(chunks, embedding_model)

print("Vector database created successfully!")
print("Total chunks:", len(chunks))


query = input("Ask a question: ")

graph = build_graph()

result = graph.invoke({
    "query": query,
    "vector_store": vector_store
})

print("\nFinal Answer:\n")
print(result["answer"])