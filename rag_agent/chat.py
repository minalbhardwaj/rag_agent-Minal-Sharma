import os
from openai import OpenAI
from dotenv import load_dotenv
from utils import format_retrieved_documents, format_citations

load_dotenv()

class ChatSession:
    def __init__(self, collection):
        self.collection = collection
        self.history = [
            {"role": "system", "content": "You are a helpful assistant. Answer questions based ONLY on the provided context. If the answer is not in the context, say 'Not found in the document'. Always include citations like [pX] at the end of sentences where facts are used."}
        ]
        # Use env var or default for local testing if needed, but intended to use real API
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def query(self, user_input, n_results=5):
        # 1. Retrieve
        results = self.collection.query(
            query_texts=[user_input],
            n_results=n_results
        )
        
        # 2. Format Context
        retrieved_docs = results['documents'][0]
        retrieved_metas = results['metadatas'][0]
        
        context_str = ""
        for doc, meta in zip(retrieved_docs, retrieved_metas):
            page = meta.get('page', '?')
            context_str += f"Content (Page {page}): {doc}\n\n"
            
        # Debug Output
        debug_info = format_retrieved_documents(results)
        
        # 3. Construct Prompt
        # We append the new user question + context to the history temporarily for the call
        # But we only store the user question in history, not the massive context to save tokens/confusion
        # Or we can put context in a system message for this turn.
        
        # Strategy: Add a user message with the context and the question.
        augmented_prompt = f"Context:\n{context_str}\n\nQuestion: {user_input}\n\nAnswer only based on the above context. Include citations."
        
        messages_for_llm = self.history.copy()
        messages_for_llm.append({"role": "user", "content": augmented_prompt})
        
        # 4. Call LLM
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo", # Or gpt-4
                messages=messages_for_llm,
                temperature=0
            )
            answer = response.choices[0].message.content
        except Exception as e:
            answer = f"Error calling LLM: {e}"

        # 5. Update History (Store strictly the q/a, or the augmented? Storing augmented bloats history)
        # Better to store just the question and answer for continuity.
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": answer})
        
        return answer, debug_info

