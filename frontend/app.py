import streamlit as st
import requests
import json
import uuid
import os

# Configure page settings
st.set_page_config(
    page_title="Local RAG Agent UI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom premium dark styling using CSS
st.markdown(
    """
    <style>
    .main {
        background-color: #0f1115;
        color: #e6e8ea;
    }
    .stTextInput>div>div>input {
        background-color: #1a1d24;
        color: #e6e8ea;
        border-color: #2a2f3a;
    }
    .stButton>button {
        background-color: #1a1d24;
        color: #e6e8ea;
        border-radius: 5px;
        border: 1px solid #2a2f3a;
    }
    .stButton>button:hover {
        border-color: #4a90e2;
        color: #4a90e2;
    }
    .stAlert {
        background-color: #1a1d24;
        border: 1px solid #2a2f3a;
    }
    .chat-citation-card {
        background-color: #161920;
        border-left: 3px solid #4a90e2;
        padding: 8px 12px;
        margin: 5px 0;
        border-radius: 0 4px 4px 0;
        font-size: 0.85em;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Backend API configuration settings
API_BASE_URL = os.environ.get("BACKEND_API_URL", "http://127.0.0.1:8000/api/v1")

# Initialize session state variables
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]  # Simple session ID string
if "messages" not in st.session_state:
    st.session_state.messages = []
if "config" not in st.session_state:
    st.session_state.config = {"llm_model": "Unknown", "embedding_model": "Unknown"}

# Helper: Fetch server configs
def fetch_configs():
    try:
        response = requests.get(f"{API_BASE_URL}/health/config", timeout=2.0)
        if response.status_code == 200:
            st.session_state.config = response.json()
    except Exception:
        pass

# Fetch config details on load
fetch_configs()

# --- SIDEBAR CONFIGURATION AREA ---
with st.sidebar:
    st.title("🤖 RAG Configs")
    st.markdown("---")

    # Display active system models
    st.markdown("### ⚙️ Local Models")
    st.markdown(f"**Embedding Model:** `{st.session_state.config.get('embedding_model', 'Connecting...')}`")
    
    # Fetch list of locally pulled models
    models_list = []
    try:
        models_res = requests.get(f"{API_BASE_URL}/models", timeout=2.0)
        if models_res.status_code == 200:
            models_list = models_res.json()
    except Exception:
        pass

    active_llm = st.session_state.config.get("llm_model", "Unknown")
    if active_llm not in models_list and active_llm != "Unknown":
        models_list.append(active_llm)

    if models_list:
        selected_model = st.selectbox(
            "Active LLM model",
            options=models_list,
            index=models_list.index(active_llm) if active_llm in models_list else 0,
            label_visibility="visible"
        )
        if selected_model != active_llm:
            with st.spinner("Switching LLM..."):
                try:
                    switch_res = requests.post(f"{API_BASE_URL}/models/switch?model_name={selected_model}", timeout=10.0)
                    if switch_res.status_code == 200:
                        st.toast(f"Switched model to {selected_model}!")
                        fetch_configs()
                        st.rerun()
                    else:
                        st.error(f"Switch failed: {switch_res.text}")
                except Exception as e:
                    st.error(f"Failed to switch model: {e}")
    
    st.markdown("---")
    st.markdown("### 💬 Chat Session")
    
    # Allow user to view and modify their session ID
    session_input = st.text_input("Active Session ID", value=st.session_state.session_id)
    if session_input != st.session_state.session_id:
        st.session_state.session_id = session_input
        # Fetch matching history from backend memory if session changes
        try:
            hist_res = requests.get(f"{API_BASE_URL}/health/memory/get?session_id={session_input}", timeout=2.0)
            if hist_res.status_code == 200:
                st.session_state.messages = hist_res.json()
        except Exception:
            st.session_state.messages = []

    # Reset chat buttons
    if st.button("🔄 Clear History", use_container_width=True):
        try:
            requests.post(f"{API_BASE_URL}/health/memory/clear?session_id={st.session_state.session_id}", timeout=2.0)
        except Exception:
            pass
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📁 Documents Sync")

    # Document upload widget
    uploaded_file = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"], label_visibility="collapsed")
    if uploaded_file is not None:
        if st.button("🚀 Ingest Uploaded File", use_container_width=True):
            with st.spinner("Uploading and indexing..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/octet-stream")}
                    res = requests.post(f"{API_BASE_URL}/documents/upload", files=files, timeout=60.0)
                    if res.status_code in [200, 201]:
                        st.toast(f"Ingested {uploaded_file.name} successfully!")
                        st.rerun()
                    else:
                        st.error(f"Ingestion failed: {res.text}")
                except Exception as e:
                    st.error(f"Error communicating with backend: {e}")

    # Document list controls
    if st.button("🔄 Refresh Document Status", use_container_width=True):
        st.rerun()

    try:
        doc_res = requests.get(f"{API_BASE_URL}/documents", timeout=2.0)
        if doc_res.status_code == 200:
            docs = doc_res.json().get("documents", [])
            if not docs:
                st.info("No documents found in documents/ folder.")
            else:
                for doc in docs:
                    doc_col, del_col = st.columns([4, 1])
                    with doc_col:
                        status_emoji = "✅" if doc["ingested"] else "❌"
                        st.markdown(
                            f"**{doc['filename']}**  \n"
                            f"<small>{status_emoji} Chunks: {doc['chunk_count']} | Size: {doc['file_size_bytes']} bytes</small>",
                            unsafe_allow_html=True
                        )
                    with del_col:
                        # Trash bin icon to request deletion
                        if st.button("🗑️", key=f"del_{doc['filename']}"):
                            try:
                                requests.delete(f"{API_BASE_URL}/documents/{doc['filename']}", timeout=5.0)
                                st.toast(f"Deleted '{doc['filename']}'")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error: {e}")
        else:
            st.error("Failed to load documents list from backend.")
    except Exception:
        st.warning("Backend API is unreachable. Check connection.")

    st.markdown("---")
    
    # Collection Reset Controls
    st.markdown("### ⚠️ Database Reset")
    if st.button("💥 Reset Vector Store", use_container_width=True):
        try:
            requests.post(f"{API_BASE_URL}/health/chromadb/reset", timeout=5.0)
            st.success("Vector store database cleared successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to reset vector database: {e}")


# --- MAIN PANEL CHAT AREA ---
st.title("💬 Local RAG Document Assistant")
st.markdown("Ask questions grounded against PDF, TXT, or Markdown documents in your directory.")

# Display historical messages in chat container
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    citations = msg.get("citations", [])
    
    with st.chat_message(role):
        st.markdown(content)
        # Render citations in assistant answers
        if role == "assistant" and citations:
            with st.expander("📚 Source Citations"):
                for cite in citations:
                    st.markdown(
                        f"<div class='chat-citation-card'>"
                        f"📁 <b>{cite['source_filename']}</b> (Chunk {cite['chunk_index']})<br/>"
                        f"🎯 Relevance Distance: <i>{cite['similarity_score']:.4f}</i><br/>"
                        f"<hr style='margin: 5px 0; border-color: #2a2f3a;'/>"
                        f"📝 <i>\"{cite.get('page_content', 'Content preview unavailable.')}\"</i>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

# Prompt user for question input
if user_prompt := st.chat_input("Type your question here..."):
    # Display human message
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Append to local message history log
    st.session_state.messages.append({"role": "user", "content": user_prompt})

    # Prepare variables to receive assistant answers
    citations = []
    full_response = ""

    # Display assistant message container
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        # Ingest parameters
        payload = {
            "session_id": st.session_state.session_id,
            "message": user_prompt,
            "k": 4
        }
        
        try:
            # Query backend streaming chat route
            response = requests.post(f"{API_BASE_URL}/chat/stream", json=payload, stream=True)
            
            if response.status_code == 200:
                # Read chunks line-by-line
                for line in response.iter_lines():
                    if line:
                        chunk = json.loads(line.decode("utf-8"))
                        
                        if chunk["type"] == "citations":
                            citations = chunk["citations"]
                        elif chunk["type"] == "content":
                            full_response += chunk["content"]
                            response_placeholder.markdown(full_response + "▌")
                
                # Render finalized response without cursor block
                response_placeholder.markdown(full_response)
                
                # Render citations container if matches found
                if citations:
                    with st.expander("📚 Source Citations"):
                        for cite in citations:
                            st.markdown(
                                f"<div class='chat-citation-card'>"
                                f"📁 <b>{cite['source_filename']}</b> (Chunk {cite['chunk_index']})<br/>"
                                f"🎯 Relevance Distance: <i>{cite['similarity_score']:.4f}</i><br/>"
                                f"<hr style='margin: 5px 0; border-color: #2a2f3a;'/>"
                                f"📝 <i>\"{cite.get('page_content', 'Content preview unavailable.')}\"</i>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                
                # Commit conversation logs to local state memory
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "citations": citations
                })

            else:
                response_placeholder.error(f"Error: Backend returned status code {response.status_code}")
                
        except Exception as e:
            response_placeholder.error(f"Failed to communicate with API server: {e}")
