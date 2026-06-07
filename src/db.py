import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "mock_authors.db")
# Ensure the data directory exists
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# Simulating database down state for testing
_SIMULATE_DB_DOWN = False

def set_db_down_simulation(status: bool):
    """Enable or disable DB down simulation for testing fallbacks."""
    global _SIMULATE_DB_DOWN
    _SIMULATE_DB_DOWN = status

def is_db_down() -> bool:
    return _SIMULATE_DB_DOWN

def get_connection():
    if _SIMULATE_DB_DOWN:
        raise sqlite3.OperationalError("Simulated database failure: connection lost.")
    return sqlite3.connect(DB_PATH)

def init_db():
    """Initializes the SQLite database and seeds mock data if empty."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. Create authors table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS authors (
            author_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE,
            whatsapp TEXT UNIQUE,
            instagram TEXT UNIQUE,
            book_title TEXT,
            final_submission_date TEXT,
            book_live_date TEXT,
            royalty_status TEXT,
            isbn TEXT,
            add_on_services TEXT,
            author_copy_status TEXT
        )
    """)
    
    # 2. Create query logs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS query_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            platform TEXT,
            user_identifier TEXT,
            query TEXT,
            intent TEXT,
            response TEXT,
            confidence REAL,
            status TEXT
        )
    """)
    
    conn.commit()
    
    # Seed mock data if authors table is empty
    cursor.execute("SELECT COUNT(*) FROM authors")
    count = cursor.fetchone()[0]
    
    if count == 0:
        mock_authors = [
            (
                "Sara J.",
                "sara.johnson@xyz.com",
                "+919876543210",
                "@sarapoetry23",
                "Whispers of the Heart",
                "2026-04-10",
                "2026-05-15",
                "Pending (Next payout: July 15, 2026)",
                "978-81-96234-12-3",
                "PR Campaign, Award Entry",
                "Delivered (Track ID: DTDC472910)"
            ),
            (
                "Rohan Mehta",
                "rohan.mehta@gmail.com",
                "+918765432109",
                "@rohan_writes",
                "Beyond the Horizon",
                "2026-05-01",
                "2026-06-15",  # Future date relative to June 7, 2026
                "Processing (Initiated on June 5, 2026)",
                "978-81-96234-55-9",
                "Bestseller Package",
                "Shipped (In Transit, BlueDart ID: 99201)"
            ),
            (
                "Priya Sharma",
                "priya.sharma@yahoo.com",
                "+917654321098",
                "@priya_verses",
                "Echoes of Love",
                "2026-03-20",
                "2026-04-25",
                "Paid (on May 10, 2026)",
                "978-81-96234-77-1",
                "None",
                "Delivered (Track ID: POST88210)"
            ),
            (
                "Alex Mercer",
                "alex.m@outlook.com",
                "+14155552671",
                "@alex_m_sci",
                "Chronicles of Tomorrow",
                "2026-05-25",
                "2026-07-01",
                "No sales registered yet",
                "978-81-96234-99-3",
                "Bestseller Package, PR Campaign, Award Entry",
                "In Printing Stage"
            )
        ]
        
        cursor.executemany("""
            INSERT INTO authors (
                name, email, whatsapp, instagram, book_title,
                final_submission_date, book_live_date, royalty_status,
                isbn, add_on_services, author_copy_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, mock_authors)
        conn.commit()
    
    conn.close()

def get_all_authors():
    """Returns list of all author profiles as dicts."""
    if _SIMULATE_DB_DOWN:
        raise sqlite3.OperationalError("Database is down")
    
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM authors")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_author_by_field(field_name: str, value: str):
    """Retrieves an author profile by a specific field (email, whatsapp, instagram, name)."""
    if _SIMULATE_DB_DOWN:
        raise sqlite3.OperationalError("Database is down")
    
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Simple injection-safe lookup
    query = f"SELECT * FROM authors WHERE {field_name} = ?"
    cursor.execute(query, (value,))
    rows = cursor.fetchall()
    conn.close()
    
    return [dict(row) for row in rows]

def log_query(platform: str, user_identifier: str, query: str, intent: str, response: str, confidence: float, status: str):
    """Logs query-response events to the query_logs table."""
    try:
        conn = sqlite3.connect(DB_PATH) # Connect directly to bypass simulation so logging can try to succeed or we log to file as fallback
        cursor = conn.cursor()
        timestamp = datetime.now().isoformat()
        cursor.execute("""
            INSERT INTO query_logs (timestamp, platform, user_identifier, query, intent, response, confidence, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (timestamp, platform, user_identifier, query, intent, response, confidence, status))
        conn.commit()
        conn.close()
    except Exception as e:
        # Fallback query logging to a text file if DB fails
        fallback_log_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fallback_logs.txt")
        os.makedirs(os.path.dirname(fallback_log_path), exist_ok=True)
        with open(fallback_log_path, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat()}] PLATFORM: {platform} | USER: {user_identifier} | QUERY: {query} | INTENT: {intent} | CONFIDENCE: {confidence} | STATUS: {status} | ERROR: {str(e)}\nRESPONSE: {response}\n{'-'*80}\n")

def get_logs():
    """Retrieves all logs from query_logs table."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM query_logs ORDER BY log_id DESC")
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    except Exception:
        # Try to read fallback logs text file if sqlite fails
        fallback_log_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fallback_logs.txt")
        if os.path.exists(fallback_log_path):
            with open(fallback_log_path, "r", encoding="utf-8") as f:
                return [{"platform": "Fallback File", "query": "File Logs", "response": f.read()}]
        return []
