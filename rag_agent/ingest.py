import os
import pypdf
import chromadb
from chromadb.utils import embedding_functions
import uuid

def extract_text_from_pdf(pdf_path):
    """
    Extracts text from a PDF file.
    Returns a list of tuples: (page_number, text_content)
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = pypdf.PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append((i + 1, text))  # 1-based page indexing
    return pages

def chunk_text(pages, chunk_size=500, overlap=50):
    """
    Chunks text while preserving page metadata.
    Returns specific chunk objects with metadata.
    """
    chunks = []
    
    for page_num, text in pages:
        words = text.split()
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            
            chunk_id = str(uuid.uuid4())
            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "page": page_num,
                    "chunk_index": i
                }
            })
            
    return chunks

def index_chunks(chunks, db_path="rag_agent/chroma_db", collection_name="pdf_docs"):
    """
    Indexes chunks into ChromaDB.
    """
    # Use valid path for persistence
    client = chromadb.PersistentClient(path=db_path)
    
    # Use default embedding function (all-MiniLM-L6-v2) implicitly or explicit
    # Chroma uses SentenceTransformerEmbeddingFunction by default if none provided
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    # Get or create collection
    collection = client.get_or_create_collection(
        name=collection_name, 
        embedding_function=embedding_func
    )
    
    # Prepare data for insertion
    if chunks:
        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        # Add to collection
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
    print(f"Indexed {len(chunks)} chunks into collection '{collection_name}'.")
    return collection

if __name__ == "__main__":
    # Test execution
    import sys
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        print(f"Processing {pdf_path}...")
        try:
            pages = extract_text_from_pdf(pdf_path)
            print(f"Extracted {len(pages)} pages.")
            chunks = chunk_text(pages)
            print(f"Created {len(chunks)} chunks.")
            index_chunks(chunks)
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Please provide a PDF path argument.")
