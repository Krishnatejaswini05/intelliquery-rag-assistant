import json
from app.setup_pipeline import build_vector_store
from app.retriever import retrieve_documents
from metrics import hit_rate

vector_store = build_vector_store()

with open("test_queries.json") as f:
    queries = json.load(f)

for q in queries:

    docs = retrieve_documents(vector_store, q["query"])

    score = hit_rate(docs, q["keywords"])

    print(q["query"], "-> hit rate:", score)