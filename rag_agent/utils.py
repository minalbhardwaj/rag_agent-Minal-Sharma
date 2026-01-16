
def format_retrieved_documents(documents):
    """
    Format retrieved documents for debug display.
    Expects a dictionary with 'documents', 'metadatas', 'distances' keys.
    """
    formatted_output = "--- RETRIEVAL DEBUG ---\n"
    
    # Chroma returns lists of lists (one list per query)
    # We assume single query processing here
    docs = documents['documents'][0]
    metas = documents['metadatas'][0]
    # Check if distances/scores are available
    scores = documents.get('distances', [[]])[0] if documents.get('distances') else ["N/A"] * len(docs)
    
    for i, (doc, meta, score) in enumerate(zip(docs, metas, scores)):
        page = meta.get('page', 'Unknown')
        formatted_output += f"Rank {i+1} | Score: {score} | Page: {page}\n"
        formatted_output += f"Content: {doc[:150]}...\n\n"
        
    formatted_output += "-----------------------\n"
    return formatted_output

def format_citations(metadatas):
    """
    Create a citation string from metadata list.
    """
    citations = set()
    for meta in metadatas:
        page = meta.get('page')
        if page:
            citations.add(f"[p{page}]")
    
    return " ".join(sorted(list(citations)))
