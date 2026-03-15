def hit_rate(retrieved_docs, expected_keywords):

    hits = 0

    for doc in retrieved_docs:
        text = doc.page_content.lower()

        for keyword in expected_keywords:
            if keyword in text:
                hits += 1
                break

    return hits / len(retrieved_docs)