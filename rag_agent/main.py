import sys
import os
import chromadb
from chromadb.utils import embedding_functions # Import to reuse in main if needed to load collection
from ingest import extract_text_from_pdf, chunk_text, index_chunks
from chat import ChatSession

def main():
    if len(sys.argv) < 2:
        print("Usage: python rag_agent/main.py <path_to_pdf>")
        sys.exit(1)
        
    pdf_path = sys.argv[1]
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF not found at {pdf_path}")
        sys.exit(1)
        
    # Database setup
    db_path = "rag_agent/chroma_db"
    collection_name = "pdf_docs"
    
    # Initialize Chroma Client
    client = chromadb.PersistentClient(path=db_path)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # Check if we need to ingest (Simple logic: if collection is empty or new PDF - for now, just append/ingest)
    # Ideally we check if this file hash is already there, but for this task, we can just attempt ingest or assume user wants to query this doc.
    # To keep it simple and stateless per run or robust:
    # We will try to get the collection. If it has data, we assume it's relevant or we can clear it for a fresh start with this PDF.
    # Given the requirements: "Input: a local PDF path... Ingestion + Indexing... Conversational Q&A"
    # It implies we should process THIS PDF.
    
    print(f"Initializing for {pdf_path}...")
    
    # For a clean demo, let's delete existing collection to ensure we query ONLY this PDF as per requirement "grounded in a provided document"
    try:
        client.delete_collection(collection_name)
    except:
        pass # Collection didn't exist
        
    # 1. Ingest
    print("Extracting text...")
    pages = extract_text_from_pdf(pdf_path)
    print(f"Found {len(pages)} pages.")
    
    print("Chunking...")
    chunks = chunk_text(pages)
    print(f"Generated {len(chunks)} chunks.")
    
    print("Indexing...")
    collection = index_chunks(chunks, db_path=db_path, collection_name=collection_name)
    
    # 2. Chat Loop
    print("\n--- Document Indexed. Ready to Chat! (Type 'exit' to quit) ---")
    session = ChatSession(collection)
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.strip().lower() in ['exit', 'quit']:
                break
                
            print("Agent: Thinking...")
            answer, debug_info = session.query(user_input)
            
            # Print Answer
            print(f"\nAgent: {answer}")
            
            # Print Retrieval Debug Info
            print(f"\n{debug_info}")
            
        except KeyboardInterrupt:
            break
            
    print("\nGoodbye!")

if __name__ == "__main__":
    main()
