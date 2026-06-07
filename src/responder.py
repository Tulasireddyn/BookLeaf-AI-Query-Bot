import os
import json
import sqlite3
from langchain_ollama import OllamaLLM
from src import db, identity, classifier, rag

llm = OllamaLLM(model="llama3.2", temperature=0.0)

def generate_personalized_response(query: str, author: dict, intent: str) -> str:
    """Uses Ollama to format a personalized response for an author using their DB fields."""
    prompt = f"""You are a polite, helpful customer support agent for BookLeaf Publishing.
Format a warm, personalized response to the customer's query using their database record below.

Customer Query: "{query}"
Intent: {intent}

Author Record:
- Name: {author.get('name')}
- Email: {author.get('email')}
- WhatsApp: {author.get('whatsapp')}
- Instagram: {author.get('instagram')}
- Book Title: {author.get('book_title')}
- Final Submission Date: {author.get('final_submission_date')}
- Book Live Date: {author.get('book_live_date')}
- Royalty Status: {author.get('royalty_status')}
- ISBN: {author.get('isbn')}
- Add-on Services: {author.get('add_on_services')}
- Author Copy Status: {author.get('author_copy_status')}

Guidelines:
1. Address the customer by their registered name: {author.get('name')}.
2. Directly answer their query using only the relevant fields. For example, if they ask about royalties, focus on 'Royalty Status'.
3. Do not mention system-internal terms like 'database record' or 'fields'.
4. Keep the tone friendly, professional, and reassuring.
5. If the book live date is in the future, reassure them it is on track.
"""
    try:
        response = llm.invoke(prompt).strip()
        return response
    except Exception as e:
        # Simple string formatting fallback
        return f"Hello {author.get('name')}, regarding your query, here is your record status for '{author.get('book_title')}':\n" \
               f"- Status: {author.get('book_live_date')} (Live date)\n" \
               f"- Royalty: {author.get('royalty_status')}\n" \
               f"- Author Copy: {author.get('author_copy_status')}"

def process_customer_query(platform: str, user_identifier: str, query: str) -> dict:
    """
    Main entrypoint to process customer support queries.
    Returns:
        {
            "response": str,
            "intent": str,
            "confidence": float,
            "status": str ("Success", "Escalated (Low Confidence)", "Escalated (DB Down)", "Escalated (No Identity)", "Escalated (Multiple Matches)"),
            "identity_method": str,
            "matched_author": dict or None
        }
    """
    # Initialize DB (creates files and tables if they don't exist)
    try:
        db.init_db()
    except Exception:
        pass # If DB down simulation is on, this might raise an error, which is fine
    
    # 1. Classify Intent
    class_res = classifier.classify_intent(query)
    intent = class_res["intent"]
    intent_confidence = class_res["confidence"]
    
    # Check for simple greeting first
    if intent == "greetings":
        response = "Hello! Welcome to BookLeaf Publishing Support. How can I help you with your publishing journey today?"
        db.log_query(platform, user_identifier, query, intent, response, 1.0, "Success")
        return {
            "response": response,
            "intent": intent,
            "confidence": 1.0,
            "status": "Success",
            "identity_method": "N/A (Greeting)",
            "matched_author": None
        }

    # 2. Identity Unification
    id_res = identity.unify_identity(platform, user_identifier)
    
    # 3. Check for DB Down Simulation
    if db.is_db_down():
        # DB is down fallback
        # Let's search the RAG for general information to provide SOME helpful answer before escalating
        rag_res = rag.query_rag(query)
        response = (
            "⚠️ [System Alert: Database Offline]\n"
            "We are currently experiencing a database outage and cannot access your personal account details.\n\n"
            f"Here is some general information from our policy guide that might help:\n{rag_res['answer']}\n\n"
            "This query has been escalated to our technical team and a human agent will follow up with you as soon as systems are restored."
        )
        status = "Escalated (DB Down)"
        db.log_query(platform, user_identifier, query, intent, response, 0.0, status)
        return {
            "response": response,
            "intent": intent,
            "confidence": 0.0,
            "status": status,
            "identity_method": id_res["method"],
            "matched_author": None
        }

    # 4. Handle intents requiring database lookup
    db_intents = ["book_status", "royalty_status", "add_on_services", "author_copies"]
    if intent in db_intents or (intent == "unknown" and id_res["matched"]):
        # We need a confident identity match
        if not id_res["matched"] or id_res["confidence"] < 0.80 or id_res["requires_verification"]:
            # Low identity confidence or no match
            # Fallback to RAG to provide general details before escalating
            rag_res = rag.query_rag(query)
            response = (
                f"We couldn't securely verify your identity details ({user_identifier} on {platform}) in our records (Confidence: {int(id_res['confidence']*100)}%).\n\n"
                f"To protect your privacy, we've escalated this to a human agent. In the meantime, here is general policy info:\n"
                f"{rag_res['answer']}\n\n"
                f"A representative will verify your account manually and get back to you."
            )
            status = "Escalated (Low Identity Confidence)"
            db.log_query(platform, user_identifier, query, intent, response, id_res["confidence"], status)
            return {
                "response": response,
                "intent": intent if intent != "unknown" else "personal_lookup_unknown",
                "confidence": id_res["confidence"],
                "status": status,
                "identity_method": id_res["method"],
                "matched_author": None
            }
        
        # Confident match found! Let's query their records.
        author = id_res["author"]
        
        # Extra check: check if there are multiple matches in the database for this name/handle
        # (This handles the explicit requirement for multiple matches fallback)
        try:
            # We search the database by the name of the matched author to see if it's unique
            # (Or if we used fuzzy match, we check if multiple authors are close)
            matches_by_name = db.get_author_by_field("name", author["name"])
            if len(matches_by_name) > 1:
                response = (
                    f"Hi {author['name']}, we found multiple accounts matching your name in our system.\n"
                    "For security reasons, we cannot display your information automatically. "
                    "This has been escalated to a human support agent who will contact you to confirm your specific account."
                )
                status = "Escalated (Multiple Matches)"
                db.log_query(platform, user_identifier, query, intent, response, 0.5, status)
                return {
                    "response": response,
                    "intent": intent,
                    "confidence": 0.5,
                    "status": status,
                    "identity_method": id_res["method"],
                    "matched_author": author
                }
        except Exception as e:
            # If checking for multiple matches fails, continue with our unified author record
            pass

        # Generate response using DB records
        response = generate_personalized_response(query, author, intent)
        status = "Success"
        db.log_query(platform, user_identifier, query, intent, response, id_res["confidence"], status)
        return {
            "response": response,
            "intent": intent,
            "confidence": id_res["confidence"],
            "status": status,
            "identity_method": id_res["method"],
            "matched_author": author
        }

    # 5. Handle FAQ queries (RAG-only)
    else: # intent == "general_faq" or "unknown" with no identity match
        rag_res = rag.query_rag(query)
        
        # If RAG is highly confident (e.g. >= 80%), we return it directly
        if rag_res["confidence"] >= 0.80 and rag_res["is_supported"]:
            response = rag_res["answer"]
            status = "Success"
            db.log_query(platform, user_identifier, query, intent, response, rag_res["confidence"], status)
            return {
                "response": response,
                "intent": "general_faq",
                "confidence": rag_res["confidence"],
                "status": status,
                "identity_method": id_res["method"],
                "matched_author": None
            }
        else:
            # Low confidence RAG
            response = (
                f"We found some policy info that might help, but it may not fully answer your question:\n\n"
                f"{rag_res['answer']}\n\n"
                f"Because this has a lower system confidence score ({int(rag_res['confidence']*100)}%), "
                f"we have escalated this to a human support agent to ensure you get the right answer."
            )
            status = "Escalated (Low RAG Confidence)"
            db.log_query(platform, user_identifier, query, intent, response, rag_res["confidence"], status)
            return {
                "response": response,
                "intent": "general_faq",
                "confidence": rag_res["confidence"],
                "status": status,
                "identity_method": id_res["method"],
                "matched_author": None
            }
