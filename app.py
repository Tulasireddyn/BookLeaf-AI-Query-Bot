import streamlit as st
import pandas as pd
import sqlite3
import os
from src import db, responder

# Set Streamlit page configuration with a premium dark layout
st.set_page_config(
    page_title="BookLeaf AI Query Bot & Identity Unifier",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection (Dark Mode, Glassmorphism, Gradients)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Main container styling */
    * {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0f111a;
        color: #e2e8f0;
    }
    
    /* Header Styling */
    .header-container {
        background: linear-gradient(135deg, #1e1b4b 0%, #311042 100%);
        padding: 2.5rem;
        border-radius: 16px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .header-title {
        background: linear-gradient(90deg, #818cf8 0%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 300;
    }
    
    /* Glassmorphic Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    /* Status Badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 20px;
        text-align: center;
    }
    .badge-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .badge-danger {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Chat Message Styling */
    .chat-bubble-user {
        background-color: #2e1065;
        border-left: 4px solid #c084fc;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .chat-bubble-bot {
        background-color: #0f172a;
        border-left: 4px solid #38bdf8;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        box-shadow: inset 0 0 10px rgba(0,0,0,0.5);
    }
    
    /* Hover effects for database records */
    .db-record {
        transition: transform 0.2s ease;
    }
    .db-record:hover {
        transform: translateY(-2px);
        border-color: rgba(236, 72, 153, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Application Title & Subtitle Banner
st.markdown("""
<div class="header-container">
    <div class="header-title">📖 BookLeaf AI Query Bot</div>
    <div class="header-subtitle">Intelligent Customer Queries & Identity Unification with Ollama</div>
</div>
""", unsafe_allow_html=True)

# Database initialization
try:
    db.init_db()
except Exception:
    pass

# Sidebar Panel - Configuration & Controls
with st.sidebar:
    st.markdown("### 🎛️ Simulation Controls")
    
    # Mode Settings
    sim_db_down = st.toggle("🔌 Simulate Database Offline", value=False, help="Turns off the SQLite database to test system recovery/RAG fallbacks.")
    db.set_db_down_simulation(sim_db_down)
    
    st.markdown("---")
    st.markdown("### 👥 Quick-Load Presets")
    st.write("Load sample scenarios from the identity resolution matrix:")
    
    presets = {
        "None": {
            "platform": "Email", "user_identifier": "", "query": ""
        },
        "Sara J. - Exact Email (Match 100%)": {
            "platform": "Email",
            "user_identifier": "sara.johnson@xyz.com",
            "query": "When will I get my royalty?"
        },
        "Sara J. - Exact WhatsApp (Match 100%)": {
            "platform": "WhatsApp",
            "user_identifier": "+91 987654 3210",
            "query": "Is my book live yet?"
        },
        "Sara J. - Fuzzy Instagram handle (Match ~85%)": {
            "platform": "Instagram",
            "user_identifier": "@sarapoetry23",
            "query": "Where's my author copy?"
        },
        "Rohan Mehta - Fuzzy Instagram (Match ~80%)": {
            "platform": "Instagram",
            "user_identifier": "@rohan_writes",
            "query": "What's the status of my bestseller package?"
        },
        "Fuzzy Name Lookup - 'Sara Johnson'": {
            "platform": "Email",
            "user_identifier": "Sara Johnson",
            "query": "When will my book be live?"
        },
        "General FAQ (RAG Flow) - No Author Account": {
            "platform": "Email",
            "user_identifier": "guest@user.com",
            "query": "Can I use a pen name for my book?"
        },
        "General FAQ (RAG Flow) - Package Details": {
            "platform": "WhatsApp",
            "user_identifier": "+91 88888 88888",
            "query": "What is included in the 1999 publishing package?"
        },
        "Spam / Out of Scope (Escalation)": {
            "platform": "Instagram",
            "user_identifier": "@stranger1",
            "query": "What is the capital of France?"
        }
    }
    
    preset_choice = st.selectbox("Choose Preset:", list(presets.keys()))
    
    st.markdown("---")
    st.markdown("### 📋 Navigation")
    menu = st.radio("Go to:", ["🤖 Chat Bot Simulator", "🗄️ Database Inspector", "📜 Interaction Logs"])
    
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    st.markdown("<small style='color: #64748b;'>Powered by LangChain + Ollama + ChromaDB</small>", unsafe_allow_html=True)

# Fill preset values dynamically
selected_preset = presets[preset_choice]

# Main Interface Content
if menu == "🤖 Chat Bot Simulator":
    st.markdown("### 💬 Live Support Simulator")
    st.write("Simulate an incoming message from a customer over one of BookLeaf's channels:")
    
    col1, col2, col3 = st.columns([2, 3, 5])
    
    with col1:
        platform = st.selectbox("Platform Channel", ["Email", "WhatsApp", "Instagram"], index=0)
        
    with col2:
        # Default value if a preset is selected
        val_id = selected_preset["user_identifier"] if selected_preset["user_identifier"] else ""
        user_identifier = st.text_input("User Identity Handle / Email / WhatsApp", value=val_id, placeholder="e.g. sara.johnson@xyz.com")
        
    with col3:
        val_q = selected_preset["query"] if selected_preset["query"] else ""
        query = st.text_input("Customer Message Query", value=val_q, placeholder="e.g. Is my book live yet?")
        
    if st.button("🚀 Process Message", use_container_width=True):
        if not user_identifier or not query:
            st.error("Please fill in both the User Identity and the Query.")
        else:
            with st.spinner("Processing through NLP & Identity pipelines..."):
                # Call Responder logic
                res = responder.process_customer_query(platform, user_identifier, query)
                
                # Show results in a clean, visual format
                st.markdown("#### ⚡ AI Orchestrator Execution Flow")
                
                # Render Chat Bubble Layout
                st.markdown(f"""
                <div class="chat-bubble-user">
                    <strong>👤 Customer ({platform} - <code>{user_identifier}</code>):</strong><br>
                    {query}
                </div>
                """, unsafe_allow_html=True)
                
                # Build the badge based on status
                status = res["status"]
                if status == "Success":
                    badge_html = f'<span class="badge badge-success">{status}</span>'
                elif "Escalated" in status:
                    badge_html = f'<span class="badge badge-warning">{status}</span>'
                else:
                    badge_html = f'<span class="badge badge-danger">{status}</span>'
                
                st.markdown(f"""
                <div class="chat-bubble-bot">
                    <strong>🤖 BookLeaf Bot:</strong> {badge_html}<br><br>
                    {res["response"].replace(chr(10), '<br>')}
                </div>
                """, unsafe_allow_html=True)
                
                # Metadata Breakdown
                st.markdown("#### 📊 Diagnostic & Decision Metadata")
                m_col1, m_col2, m_col3 = st.columns(3)
                
                with m_col1:
                    st.markdown(f"""
                    <div class="glass-card">
                        <h5>🎯 Intent Classification</h5>
                        <p><strong>Detected Intent:</strong> <code>{res["intent"]}</code></p>
                        <p><strong>Classification Confidence:</strong> {int(res["confidence"]*100)}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with m_col2:
                    st.markdown(f"""
                    <div class="glass-card">
                        <h5>🆔 Identity Unification</h5>
                        <p><strong>Matching Strategy:</strong> {res["identity_method"]}</p>
                        <p><strong>Identified Profile:</strong> {res["matched_author"]["name"] if res["matched_author"] else "None (Guest/FAQ Mode)"}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with m_col3:
                    st.markdown(f"""
                    <div class="glass-card">
                        <h5>🛡️ Error & Fallback Status</h5>
                        <p><strong>Database Offline:</strong> {"🚨 YES (Simulated)" if sim_db_down else "✅ NO (Normal)"}</p>
                        <p><strong>Action Taken:</strong> {"Human Hand-off Logged" if "Escalated" in status else "Auto-responded"}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show author profile card if matched
                if res["matched_author"]:
                    author = res["matched_author"]
                    st.markdown("#### 🗃️ Matched Database Author Profile")
                    
                    p_col1, p_col2 = st.columns(2)
                    with p_col1:
                        st.json({
                            "Name": author.get("name"),
                            "Email": author.get("email"),
                            "WhatsApp": author.get("whatsapp"),
                            "Instagram": author.get("instagram"),
                            "Book Title": author.get("book_title"),
                        })
                    with p_col2:
                        st.json({
                            "Submission Date": author.get("final_submission_date"),
                            "Book Live Date": author.get("book_live_date"),
                            "Royalty Status": author.get("royalty_status"),
                            "ISBN": author.get("isbn"),
                            "Add-on Services": author.get("add_on_services")
                        })

elif menu == "🗄️ Database Inspector":
    st.markdown("### 🗄️ Supabase Mock Database Viewer (SQLite)")
    st.write("This table simulates our primary author datastore. Changes are synced instantly.")
    
    if sim_db_down:
        st.error("🚨 DATABASE OFFLINE: Simulation active. Disable 'Simulate Database Offline' in the sidebar to view records.")
    else:
        try:
            authors_list = db.get_all_authors()
            df = pd.DataFrame(authors_list)
            
            # Format DataFrame columns nicely
            df.columns = [col.replace("_", " ").title() for col in df.columns]
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown("#### 💡 Identity Unification Matrix")
            st.write("How BookLeaf maps different contact interfaces into unified profiles:")
            
            for author in authors_list:
                st.markdown(f"""
                <div class="glass-card db-record">
                    <strong>👤 Unified ID: {author['name']}</strong> (Book: <em>"{author['book_title']}"</em>)<br>
                    📧 Email: <code>{author['email']}</code> | 
                    💬 WhatsApp: <code>{author['whatsapp']}</code> | 
                    📸 Instagram: <code>{author['instagram']}</code>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error fetching data: {e}")

elif menu == "📜 Interaction Logs":
    st.markdown("### 📜 System Interaction Logs")
    st.write("View all natural language queries processed, intents classified, confidence logs, and resolutions:")
    
    try:
        logs_list = db.get_logs()
        if not logs_list:
            st.info("No query logs registered yet. Run some customer queries to populate logs.")
        else:
            # Check if logs are from fallback file
            if logs_list and logs_list[0].get("platform") == "Fallback File":
                st.warning("⚠️ Reading fallback flat logs due to SQLite simulated failure:")
                st.text_area("Fallback Logs File Content", value=logs_list[0]["response"], height=400)
            else:
                df_logs = pd.DataFrame(logs_list)
                # Sort columns nicely
                columns_order = ["log_id", "timestamp", "platform", "user_identifier", "query", "intent", "confidence", "status", "response"]
                # Keep only existing columns
                columns_order = [c for c in columns_order if c in df_logs.columns]
                df_logs = df_logs[columns_order]
                
                # Format header
                df_logs.columns = [c.replace("_", " ").title() for c in df_logs.columns]
                st.dataframe(df_logs, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Error reading logs: {e}")
