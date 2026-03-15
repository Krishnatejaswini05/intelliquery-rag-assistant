from fastapi import FastAPI
from langgraph_flow import build_graph
from setup_pipeline import build_vector_store

app = FastAPI()

# Build the vector store once when the API starts
vector_store = build_vector_store()

# Build the LangGraph workflow
graph = build_graph()

@app.post("/query")
def query_system(question: str):

    try:
        result = graph.invoke({
            "query": question,
            "vector_store": vector_store
        })

        return {"answer": result["answer"]}

    except Exception as e:
        return {"error": str(e)}