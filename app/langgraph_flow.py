from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from retriever import retrieve_documents
from langchain_community.chat_models import ChatOllama



class GraphState(TypedDict):
    query: str
    vector_store: object
    analyzed_query: str
    sub_queries: List[str]
    documents: List
    filtered_docs: List
    answer: str


def retrieval_node(state):

    vector_store = state["vector_store"]
    sub_queries = state["sub_queries"]

    all_docs = []

    for q in sub_queries:
        docs = retrieve_documents(vector_store, q)
        all_docs.extend(docs)

    return {
        "documents": all_docs
    }


def query_analyzer(state):

    query = state["query"]

    analyzed_query = query.lower().strip()

    return {
        "analyzed_query": analyzed_query
    }


def query_decomposition(state):

    query = state["analyzed_query"]

    # simple rule-based splitting
    if " and " in query:
        sub_queries = query.split(" and ")
    elif " vs " in query:
        sub_queries = query.split(" vs ")
    elif " difference between " in query:
        parts = query.replace("difference between", "").split(" and ")
        sub_queries = parts
    else:
        sub_queries = [query]

    return {
        "sub_queries": sub_queries
    }

def answer_node(state):

    query = state["query"]
    docs = state["filtered_docs"]

    context = "\n\n".join([doc.page_content for doc in docs])

    llm = ChatOllama(
        model="tinyllama",
        temperature=0
    )

    prompt = f"""
You are an AI research assistant.

Answer the question clearly and concisely.

Use the context below if it is relevant.
If the context does not contain the answer,
use your knowledge.

Explain the concept in 3–5 sentences.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }
def context_refinement(state):

    docs = state["documents"]

    unique_docs = []
    seen = set()

    for doc in docs:
        text = doc.page_content
        if text not in seen:
            seen.add(text)
            unique_docs.append(doc)

    return {
        "filtered_docs": unique_docs
    }

from langgraph.graph import StateGraph, END

def build_graph():

    workflow = StateGraph(GraphState)

    workflow.add_node("analyze", query_analyzer)
    workflow.add_node("decompose", query_decomposition)
    workflow.add_node("retrieve", retrieval_node)
    workflow.add_node("refine", context_refinement)
    workflow.add_node("answer", answer_node)

    workflow.set_entry_point("analyze")

    workflow.add_edge("analyze", "decompose")
    workflow.add_edge("decompose", "retrieve")
    workflow.add_edge("retrieve", "refine")
    workflow.add_edge("refine", "answer")
    workflow.add_edge("answer", END)

    return workflow.compile()