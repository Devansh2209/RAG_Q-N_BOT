import streamlit as st
import requests
import os
from typing import List, Dict
import time

# Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

def init_session_state():
    """Initialize session state variables"""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'documents_uploaded' not in st.session_state:
        st.session_state.documents_uploaded = False

def call_backend(endpoint: str, method: str = "GET", data: dict = None):
    """Make API calls to backend"""
    url = f"{BACKEND_URL}{endpoint}"
    
    try:
        if method == "GET":
            response = requests.get(url)
        elif method == "POST":
            response = requests.post(url, json=data)
        elif method == "DELETE":
            response = requests.delete(url)
        
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to backend: {str(e)}")
        return None

def upload_file(file):
    """Upload file to backend"""
    files = {"file": (file.name, file.getvalue(), file.type)}
    try:
        response = requests.post(f"{BACKEND_URL}/upload-file", files=files)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error uploading file: {str(e)}")
        return None

def main():
    st.set_page_config(
        page_title="Document Q&A Bot",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Document Q&A Bot")
    st.markdown("Ask questions about your uploaded documents using AI-powered search!")
    
    init_session_state()
    
    # Sidebar for document management
    with st.sidebar:
        st.header("Document Management")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Document",
            type=['pdf', 'txt', 'docx'],
            help="Upload PDF, TXT, or DOCX files"
        )
        
        if uploaded_file:
            if st.button("Process Document"):
                with st.spinner("Processing document..."):
                    result = upload_file(uploaded_file)
                    if result:
                        st.success("Document processed successfully!")
                        st.session_state.documents_uploaded = True
        
        # Text upload
        st.subheader("Or paste text content")
        doc_name = st.text_input("Document Name")
        doc_content = st.text_area("Content", height=150)
        
        if st.button("Upload Text") and doc_name and doc_content:
            with st.spinner("Uploading text..."):
                result = call_backend("/upload-text", "POST", {
                    "document_name": doc_name,
                    "content": doc_content
                })
                if result:
                    st.success("Text uploaded successfully!")
                    st.session_state.documents_uploaded = True
        
        # Clear documents
        if st.button("Clear All Documents"):
            result = call_backend("/clear-documents", "DELETE")
            if result:
                st.success("All documents cleared!")
                st.session_state.documents_uploaded = False
                st.session_state.chat_history = []
        
        # System status
        st.header("System Status")
        health = call_backend("/health")
        if health:
            st.info(f"📊 Documents in database: {health['vector_db_count']}")
            st.success("✅ Backend connected")
        else:
            st.error("❌ Backend not connected")
    
    # Main chat interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Chat with Your Documents")
        
        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("View Sources"):
                        for i, source in enumerate(message["sources"]):
                            st.write(f"**Source {i+1}:**")
                            st.text(source["content"][:200] + "...")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to chat
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)
            
            # Get AI response
            with st.chat_message("assistant"):
                with st.spinner("Searching documents..."):
                    response = call_backend("/query", "POST", {
                        "question": prompt,
                        "chat_history": st.session_state.chat_history
                    })
                
                if response:
                    st.write(response["answer"])
                    
                    # Display confidence
                    confidence_color = "green" if response["confidence"] > 0.7 else "orange" if response["confidence"] > 0.4 else "red"
                    st.markdown(f"Confidence: :{confidence_color}[{response['confidence']:.2%}]")
                    
                    # Display sources
                    with st.expander("View Source Documents"):
                        for i, source in enumerate(response["source_documents"]):
                            st.write(f"**Source {i+1}** (from: {source.get('metadata', {}).get('name', 'Unknown')})")
                            st.text(source["content"][:300] + "..." if len(source["content"]) > 300 else source["content"])
                            st.divider()
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "role": "assistant", 
                        "content": response["answer"],
                        "sources": response["source_documents"]
                    })
                else:
                    st.error("Failed to get response from the server")
    
    with col2:
        st.header("How to Use")
        st.markdown("""
        1. **Upload Documents**: Use the sidebar to upload PDF, TXT, or DOCX files
        2. **Ask Questions**: Type your questions in the chat interface
        3. **View Sources**: Expand source sections to see which documents provided the answers
        
        **Features:**
        - 📁 Multiple document types supported
        - 🔍 Semantic search across all documents
        - 📊 Confidence scoring for answers
        - 🔗 Source attribution for transparency
        """)
        
        if not st.session_state.documents_uploaded:
            st.warning("⚠️ Upload documents to start asking questions!")

if __name__ == "__main__":
    main()