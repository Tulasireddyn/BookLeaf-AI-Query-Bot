import os
import json
import re
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
KB_PATH = os.path.join(BASE_DIR, "knowledge_base.txt")
CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma_store")

# Initialize models
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model="llama3.2", temperature=0.0)

# Global vector store instance
_vector_store = None

def get_vector_store():
    """Lazy initialization of Chroma vector store."""
    global _vector_store
    if _vector_store is not None:
        return _vector_store
    
    # Check if store already exists on disk
    if os.path.exists(CHROMA_DIR) and len(os.listdir(CHROMA_DIR)) > 0:
        print("Loading existing Chroma vector store...")
        _vector_store = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    else:
        print("Chroma vector store not found. Building from knowledge_base.txt...")
        if not os.path.exists(KB_PATH):
            raise FileNotFoundError(f"Knowledge base file not found at: {KB_PATH}")
        
        loader = TextLoader(KB_PATH, encoding="utf-8")
        documents = loader.load()
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split knowledge base into {len(chunks)} chunks.")
        
        # Build Chroma DB
        os.makedirs(CHROMA_DIR, exist_ok=True)
        _vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DIR
        )
        print("Vector store successfully built and saved to disk.")
        
    return _vector_store

def query_rag(query_text: str, k: int = 3) -> dict:
    """
    Queries the vector store for relevant chunks, and uses Ollama
    to generate an answer and evaluate context-matching confidence.
    """
    try:
        store = get_vector_store()
    except Exception as e:
        # Fallback if RAG vector DB is down
        return {
            "answer": "I'm having trouble accessing our knowledge base system right now.",
            "confidence": 0.0,
            "sources": [],
            "error": str(e)
        }
    
    # Retrieve relevant documents
    docs = store.similarity_search_with_relevance_scores(query_text, k=k)
    
    context = ""
    sources = []
    for doc, score in docs:
        context += f"\n--- Chunk (Similarity: {score:.2f}) ---\n{doc.page_content}\n"
        sources.append({
            "content": doc.page_content,
            "score": float(score)
        })
        
    # Prompt LLM to answer using context and evaluate confidence
    prompt = f"""You are a helpful customer support bot for BookLeaf Publishing.
Answer the customer's query using ONLY the provided context from our company policy and knowledge base.

Context:
{context}

Customer Query:
{query_text}

Guidelines:
1. Rely ONLY on the provided context. If the answer cannot be found in the context, set "is_supported_by_context" to false.
2. Provide a polite, clear, and professional response to the customer.
3. Be concise and specific.
4. Output your response ONLY as a valid JSON object in the following format:
{{
  "answer": "<your response here>",
  "confidence_score": <integer from 0 to 100 based on how well the context answers the query>,
  "is_supported_by_context": true/false
}}
"""
    try:
        response_text = llm.invoke(prompt).strip()
        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            return {
                "answer": data.get("answer", "No answer generated."),
                "confidence": float(data.get("confidence_score", 0)) / 100.0,
                "sources": sources,
                "is_supported": bool(data.get("is_supported_by_context", False))
            }
    except Exception as e:
        print(f"Error generating LLM response for RAG: {e}")
        
    return {
        "answer": "I encountered an error trying to process your request.",
        "confidence": 0.0,
        "sources": sources,
        "is_supported": False
    }
