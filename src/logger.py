from src import db

def log_interaction(platform: str, user_identifier: str, query: str, intent: str, response: str, confidence: float, status: str):
    """
    Logs an interaction to the database or fallback file.
    """
    db.log_query(platform, user_identifier, query, intent, response, confidence, status)

def retrieve_logs():
    """
    Retrieves all interaction logs.
    """
    return db.get_logs()
