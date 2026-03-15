import streamlit as st
from langgraph_flow import build_graph
from setup_pipeline import build_vector_store

st.title("IntelliQuery – RAG Knowledge Assistant")

# Cache the system so it loads only once
@st.cache_resource
def load_system():
    vector_store = build_vector_store()
    graph = build_graph()
    return vector_store, graph

vector_store, graph = load_system()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
query = st.chat_input("Ask a question")

if query:

    # show user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    # run RAG system
    result = graph.invoke({
        "query": query,
        "vector_store": vector_store
    })

    answer = result.get("answer", "No answer generated.")

    # show assistant response
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Show retrieved context
    st.subheader("Retrieved Context")

    docs = result.get("filtered_docs", [])

    for i, doc in enumerate(docs):
        st.write(f"Chunk {i+1}")
        st.write(doc.page_content)
        st.write("---")