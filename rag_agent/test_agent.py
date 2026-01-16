import os
import sys
import chromadb
from chromadb.utils import embedding_functions
from ingest import extract_text_from_pdf, chunk_text, index_chunks
from chat import ChatSession

def test_rag_agent():
    pdf_path = "AEL_Earnings_Presentation_Q2-FY26.pdf" # Assumes in current dir
    if not os.path.exists(pdf_path):
        print(f"Skipping test: {pdf_path} not found.")
        return

    print("--- Setting up Test Environment ---")
    db_path = "rag_agent/test_chroma_db"
    collection_name = "test_pdf_docs"
    
    # Clean setup
    try:
        import shutil
        if os.path.exists(db_path):
            shutil.rmtree(db_path)
    except:
        pass

    print("--- Running Ingestion ---")
    pages = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(pages)
    print(f"Index {len(chunks)} chunks...")
    index_chunks(chunks, db_path=db_path, collection_name=collection_name)
    
    print("--- Initializing Chat Session ---")
    client = chromadb.PersistentClient(path=db_path)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = client.get_collection(name=collection_name, embedding_function=embedding_func)
    session = ChatSession(collection)
    
    test_cases = [
        {
            "type": "Grounded fact",
            "q": "What are the major business segments discussed in the document?",
            "check": lambda a: len(a) > 20 and "[" in a # Basic check for content and citation
        },
        {
            "type": "Numeric question",
            "q": "What is the consolidated total income in H1-26?",
            "check": lambda a: "40,000" in a or "44" in a or "crore" in a.lower() # Flex check, adjust based on PDF content
        },
        {
            "type": "Negative control",
            "q": "What is the CEO’s email address?",
            "check": lambda a: "not found" in a.lower()
        },
        {
            "type": "Conversational follow-up Q1",
            "q": "Summarize airport performance in H1-26.",
            "check": lambda a: "airport" in a.lower()
        },
        {
            "type": "Conversational follow-up Q2",
            "q": "Break that down into passenger and cargo changes.",
            "check": lambda a: "passenger" in a.lower() or "cargo" in a.lower()
        }
    ]
    
    print("\n--- Running Acceptance Tests ---")
    for case in test_cases:
        print(f"\n[{case['type']}] Q: {case['q']}")
        answer, debug = session.query(case['q'])
        print(f"A: {answer}")
        
        try:
            if case['check'](answer):
                print(">> PASS")
            else:
                print(">> FAIL (Check failed)")
        except Exception as e:
            print(f">> FAIL (Error: {e})")
            
    # Cleanup
    # shutil.rmtree(db_path)

if __name__ == "__main__":
    test_rag_agent()
