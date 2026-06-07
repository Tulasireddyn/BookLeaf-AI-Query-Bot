import re
import json
from rapidfuzz import fuzz
from langchain_ollama import OllamaLLM
from src import db

# Initialize LLM for fallback verification
llm = OllamaLLM(model="llama3.2", temperature=0.0)

def normalize_whatsapp(number: str) -> str:
    """Normalizes phone numbers to digits only, keeping '+' if present."""
    if not number:
        return ""
    # Remove all characters except digits and '+'
    cleaned = re.sub(r"[^\d+]", "", number)
    # If it starts with '91' and is 10 digits without + or 91, or starts with '0'
    return cleaned

def normalize_email(email: str) -> str:
    """Normalizes emails to lowercase and strips whitespace."""
    if not email:
        return ""
    return email.strip().lower()

def normalize_handle(handle: str) -> str:
    """Normalizes social media handles by lowering and removing '@'."""
    if not handle:
        return ""
    return handle.strip().lower().lstrip("@")

def extract_name_from_email(email: str) -> str:
    """Extracts the username portion of an email and cleans it up."""
    email = normalize_email(email)
    if "@" in email:
        username = email.split("@")[0]
        # Replace common separators with spaces
        return re.sub(r"[._-]", " ", username).strip()
    return email

def ask_llm_to_verify(identifier: str, platform: str, author_profile: dict) -> dict:
    """
    Uses Ollama to verify if a contact identifier from a platform
    belongs to the given author profile.
    """
    prompt = f"""You are an Identity Verification system. Analyze if the following contact details belong to the same physical person.

Contact attempt:
- Platform: {platform}
- Input Identifier: {identifier}

Database Author Profile:
- Name: {author_profile.get('name')}
- Email: {author_profile.get('email')}
- WhatsApp: {author_profile.get('whatsapp')}
- Instagram: {author_profile.get('instagram')}
- Book Title: {author_profile.get('book_title')}

Compare the input identifier with the author's database profile. Consider abbreviations, first/last names, nicknames, email formats, and social media handles.

Respond ONLY with a JSON object in the following format:
{{
  "is_match": true/false,
  "confidence_score": <integer between 0 and 100>,
  "reasoning": "<brief one-sentence explanation>"
}}
"""
    try:
        response_text = llm.invoke(prompt).strip()
        # Find JSON block
        json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            return {
                "is_match": bool(data.get("is_match", False)),
                "confidence_score": float(data.get("confidence_score", 0)) / 100.0,
                "reasoning": data.get("reasoning", "LLM evaluation complete.")
            }
    except Exception as e:
        print(f"LLM verification failed: {e}")
    
    return {"is_match": False, "confidence_score": 0.0, "reasoning": "Failed to verify via LLM."}

def unify_identity(platform: str, identifier: str) -> dict:
    """
    Unifies client identity. Maps inputs from various platforms to a database author profile.
    Returns:
        {
            "matched": bool,
            "author": dict or None,
            "confidence": float (0.0 to 1.0),
            "method": str,
            "requires_verification": bool,
            "reasoning": str
        }
    """
    # 0. Check if database is down
    try:
        all_authors = db.get_all_authors()
    except Exception as e:
        return {
            "matched": False,
            "author": None,
            "confidence": 0.0,
            "method": "Database Down Fallback",
            "requires_verification": True,
            "reasoning": f"Database query failed: {str(e)}. Escalate to human."
        }

    platform = platform.lower().strip()
    identifier_clean = identifier.strip()

    # 1. Direct match on exact fields (normalized)
    if platform == "email":
        norm_input = normalize_email(identifier_clean)
        for author in all_authors:
            if author.get("email") and normalize_email(author["email"]) == norm_input:
                return {
                    "matched": True,
                    "author": author,
                    "confidence": 1.0,
                    "method": "Exact Email Match",
                    "requires_verification": False,
                    "reasoning": f"Exact email match found in database for '{identifier_clean}'."
                }
    elif platform in ["whatsapp", "phone", "whatsapp/phone"]:
        norm_input = normalize_whatsapp(identifier_clean)
        for author in all_authors:
            if author.get("whatsapp") and normalize_whatsapp(author["whatsapp"]) == norm_input:
                return {
                    "matched": True,
                    "author": author,
                    "confidence": 1.0,
                    "method": "Exact WhatsApp Match",
                    "requires_verification": False,
                    "reasoning": f"Exact WhatsApp/phone match found in database for '{identifier_clean}'."
                }
    elif platform in ["instagram", "insta", "social"]:
        norm_input = normalize_handle(identifier_clean)
        for author in all_authors:
            if author.get("instagram") and normalize_handle(author["instagram"]) == norm_input:
                return {
                    "matched": True,
                    "author": author,
                    "confidence": 1.0,
                    "method": "Exact Instagram Match",
                    "requires_verification": False,
                    "reasoning": f"Exact Instagram handle match found in database for '{identifier_clean}'."
                }

    # 2. Fuzzy match checks
    best_fuzzy_author = None
    best_fuzzy_score = 0.0
    best_fuzzy_field = ""

    for author in all_authors:
        scores = []
        
        # Check against name
        name_score = fuzz.token_set_ratio(identifier_clean.lower(), author["name"].lower())
        scores.append((name_score, "name"))
        
        # Check against email name
        email_name = extract_name_from_email(author["email"])
        email_score = fuzz.token_set_ratio(identifier_clean.lower(), email_name.lower())
        scores.append((email_score, "email name"))
        
        # Check against instagram handle
        insta_handle = normalize_handle(author["instagram"])
        insta_score = fuzz.token_set_ratio(normalize_handle(identifier_clean), insta_handle)
        scores.append((insta_score, "instagram handle"))

        max_score, field = max(scores, key=lambda x: x[0])
        
        # Normalize to 0-1 range
        normalized_score = max_score / 100.0
        
        if normalized_score > best_fuzzy_score:
            best_fuzzy_score = normalized_score
            best_fuzzy_author = author
            best_fuzzy_field = field

    # 3. Decision threshold based on fuzzy score
    if best_fuzzy_score >= 0.85:
        # High confidence fuzzy match
        return {
            "matched": True,
            "author": best_fuzzy_author,
            "confidence": best_fuzzy_score,
            "method": f"Fuzzy Match ({best_fuzzy_field})",
            "requires_verification": False,
            "reasoning": f"High confidence fuzzy match ({int(best_fuzzy_score*100)}%) on author {best_fuzzy_field}."
        }
    
    elif best_fuzzy_score >= 0.45:
        # Moderate confidence: Trigger LLM check
        llm_result = ask_llm_to_verify(identifier_clean, platform, best_fuzzy_author)
        
        if llm_result["is_match"] and llm_result["confidence_score"] >= 0.70:
            # LLM confirmed the match
            # Combine fuzzy score and LLM score
            combined_confidence = (best_fuzzy_score + llm_result["confidence_score"]) / 2.0
            
            # Since LLM confirmed it, check if we still need manual check (under 80% combined)
            requires_verification = combined_confidence < 0.80
            
            return {
                "matched": True,
                "author": best_fuzzy_author,
                "confidence": combined_confidence,
                "method": "LLM-assisted Fuzzy Match",
                "requires_verification": requires_verification,
                "reasoning": f"LLM confirmed fuzzy match. Combined confidence: {int(combined_confidence*100)}%. Reasoning: {llm_result['reasoning']}"
            }
        else:
            # LLM did not confirm with high confidence
            return {
                "matched": False,
                "author": None,
                "confidence": best_fuzzy_score,
                "method": "Failed LLM Verification",
                "requires_verification": True,
                "reasoning": f"Ambiguous identity. Fuzzy match suggested {best_fuzzy_author['name']} ({int(best_fuzzy_score*100)}%), but LLM verification failed or confidence was too low. Escalate to human."
            }
            
    # 4. Low confidence
    return {
        "matched": False,
        "author": None,
        "confidence": best_fuzzy_score,
        "method": "No Match",
        "requires_verification": True,
        "reasoning": f"No matches found. Best similarity score was only {int(best_fuzzy_score*100)}%. Escalate to human."
    }
