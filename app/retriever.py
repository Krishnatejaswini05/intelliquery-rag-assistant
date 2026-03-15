def retrieve_documents(vector_store, query):

    docs = vector_store.similarity_search(query, k=4)

    print("\nRetrieved Documents:\n")

    for i, doc in enumerate(docs):
        print(f"Result {i+1}")
        print(doc.page_content[:300])
        print("-----")

    return docs