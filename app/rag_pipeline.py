from retriever import retrieve_documents
from langchain_community.chat_models import ChatOllama


def generate_answer(vector_store, query):

    # retrieve documents
    docs = retrieve_documents(vector_store, query)

    # initialize local LLM
    llm = ChatOllama(
        model="tinyllama",
        temperature=0
    )

    # Case 1: No documents retrieved → use general knowledge
    if len(docs) == 0:

        prompt = f"""
Answer the following question using your general knowledge.

Question:
{query}
"""

        response = llm.invoke(prompt)

        return response.content

    # Case 2: Documents found → use RAG
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful AI assistant.

Use the context below if it is relevant.
If the context does not contain the answer,
you may answer using your general knowledge.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    return response.content