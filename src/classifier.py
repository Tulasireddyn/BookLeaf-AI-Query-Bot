import json
import re
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="llama3.2", temperature=0.0)

VALID_INTENTS = [
    "book_status",
    "royalty_status",
    "add_on_services",
    "author_copies",
    "general_faq",
    "greetings",
    "unknown"
]

def classify_intent(query_text: str) -> dict:
    """
    Classifies the user query into one of the known intents using Ollama.
    Returns:
        {
            "intent": str,
            "confidence": float (0.0 to 1.0),
            "reasoning": str
        }
    """
    prompt = f"""You are a Customer Query Intent Classifier. Analyze the user's query and classify it into exactly one of the following categories:

1. book_status: questions about publishing timeline, final submission date, book live date, whether a book is live yet.
2. royalty_status: questions about royalty payments, when royalties are paid, royalty reports, earnings.
3. add_on_services: questions about add-on status, bestseller package, PR campaign, awards, or extra services.
4. author_copies: questions about author copies, shipping status, tracking ID, delivery.
5. general_faq: general questions about the 21-Day writing challenge, packages, refunds, pen names, publishing without the challenge, dashboard login, formatting guidelines.
6. greetings: polite greetings (hi, hello, good morning) or thanks (thank you, thanks).
7. unknown: questions that are completely unrelated to BookLeaf Publishing, out of scope, or spam.

Query: "{query_text}"

Respond ONLY with a JSON object in this format:
{{
  "intent": "<one of the 7 category names above>",
  "confidence_score": <float between 0.0 and 1.0>,
  "reasoning": "<brief explanation>"
}}
"""
    try:
        response_text = llm.invoke(prompt).strip()
        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            intent = data.get("intent", "unknown").strip().lower()
            if intent not in VALID_INTENTS:
                intent = "unknown"
            
            return {
                "intent": intent,
                "confidence": float(data.get("confidence_score", 0.5)),
                "reasoning": data.get("reasoning", "Classified by LLM.")
            }
    except Exception as e:
        print(f"Error during intent classification: {e}")
        
    # Simple rule-based fallback if LLM classification fails
    query_lower = query_text.lower()
    if any(w in query_lower for w in ["hi", "hello", "hey", "greetings", "thanks", "thank you"]):
        return {"intent": "greetings", "confidence": 0.8, "reasoning": "Rule-based greeting match"}
    elif any(w in query_lower for w in ["royalty", "payment", "earnings", "commission", "money"]):
        return {"intent": "royalty_status", "confidence": 0.7, "reasoning": "Rule-based royalty keyword match"}
    elif any(w in query_lower for w in ["live", "publish", "timeline", "when will", "status of my book"]):
        return {"intent": "book_status", "confidence": 0.7, "reasoning": "Rule-based book status keyword match"}
    elif any(w in query_lower for w in ["copy", "copies", "tracking", "ship", "delivered", "where is my book"]):
        return {"intent": "author_copies", "confidence": 0.7, "reasoning": "Rule-based author copy keyword match"}
    elif any(w in query_lower for w in ["bestseller", "pr", "marketing", "add-on", "package", "service"]):
        return {"intent": "add_on_services", "confidence": 0.7, "reasoning": "Rule-based add-on keyword match"}
        
    return {
        "intent": "unknown",
        "confidence": 0.3,
        "reasoning": "Rule-based fallback: ambiguous query."
    }
