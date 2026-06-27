# app.py
# Streamlit Web Interface for FinanceRAG

import streamlit as st
import os
from pathlib import Path
from rag_pipeline import FinanceRAGPipeline
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure page
st.set_page_config(
    page_title="💰 FinanceRAG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.markdown("# 📈 FinanceRAG: AI-Powered Financial Q&A")
st.markdown("Ask questions about your financial documents using AI-powered retrieval.")
st.markdown("---")

# Initialize session state
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "pipeline_ready" not in st.session_state:
    st.session_state.pipeline_ready = False

# ============================================================================
# SIDEBAR - Configuration & Controls
# ============================================================================

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # Model selection
    model = st.selectbox(
        "Select LLM Model",
        ["gpt-3.5-turbo", "gpt-4"],
        help="gpt-4 is more accurate but ~10x more expensive"
    )
    
    # Chunk size
    chunk_size = st.slider(
        "Chunk Size (characters)",
        min_value=500,
        max_value=2000,
        value=1000,
        step=100,
        help="Larger = more context but slower search. 1000 is balanced."
    )
    
    st.markdown("---")
    
    # Initialize Pipeline
    st.markdown("## 🚀 Initialize Pipeline")
    if st.button("Initialize Pipeline", use_container_width=True):
        try:
            st.session_state.pipeline = FinanceRAGPipeline(
                chunk_size=chunk_size,
                model_name=model
            )
            st.success("✅ Pipeline initialized!")
        except Exception as e:
            st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    
    # Upload Documents
    st.markdown("## 📄 Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if uploaded_files and st.button("📥 Process Documents", use_container_width=True):
        if st.session_state.pipeline is None:
            st.error("❌ Please initialize pipeline first!")
        else:
            # Save uploaded files temporarily
            file_paths = []
            temp_dir = "temp_uploads"
            os.makedirs(temp_dir, exist_ok=True)
            
            with st.spinner("Processing documents..."):
                try:
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        file_paths.append(file_path)
                    
                    # Process
                    st.session_state.pipeline.initialize_from_files(file_paths)
                    st.session_state.pipeline_ready = True
                    st.success("✅ Documents processed!")
                    st.balloons()
                
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    
    # Load Existing Index
    st.markdown("## 📂 Load Saved Index")
    if st.button("Load Existing Index", use_container_width=True):
        if st.session_state.pipeline is None:
            st.error("❌ Please initialize pipeline first!")
        else:
            try:
                with st.spinner("Loading index..."):
                    st.session_state.pipeline.vector_store = st.session_state.pipeline.load_index()
                    st.session_state.pipeline.setup_qa_chain()
                    st.session_state.pipeline_ready = True
                st.success("✅ Index loaded!")
            except FileNotFoundError:
                st.error("❌ No saved index found. Process documents first!")
            except Exception as e:
                st.error(f"❌ Error: {e}")

# ============================================================================
# MAIN AREA - Questions & Answers
# ============================================================================

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("## 🔍 Ask Questions")
    
    if not st.session_state.pipeline_ready:
        st.info(
            "👈 **Get started:**\n\n"
            "1. Click 'Initialize Pipeline' in sidebar\n"
            "2. Upload a PDF file\n"
            "3. Click 'Process Documents'\n"
            "4. Then ask questions here!"
        )
    else:
        # Question input
        question = st.text_area(
            "Your question:",
            placeholder="e.g., What were the main revenue sources in 2023?",
            height=100
        )
        
        if st.button("🚀 Get Answer", type="primary", use_container_width=True):
            if not question.strip():
                st.warning("⚠️ Please enter a question!")
            else:
                with st.spinner("Searching documents and generating answer..."):
                    try:
                        result = st.session_state.pipeline.query(question)
                        
                        # Display answer
                        st.markdown("### 📝 Answer")
                        st.write(result["answer"])
                        
                        # Display sources
                        st.markdown("### 📚 Source Documents")
                        
                        if result["sources"]:
                            for i, source in enumerate(result["sources"], 1):
                                with st.expander(f"📄 Source {i}"):
                                    st.markdown("**Content:**")
                                    st.write(source.page_content)
                                    st.markdown("**Metadata:**")
                                    st.json(source.metadata)
                        else:
                            st.info("No sources found")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
                        st.info("Make sure you've processed documents first!")

with col2:
    st.markdown("## 💡 Example Questions")
    
    examples = [
        "What was the total revenue?",
        "What are the profit margins?",
        "Who is the CEO?",
        "What risks are mentioned?",
        "What is the company strategy?"
    ]
    
    st.write("Try asking:")
    for q in examples:
        st.text(f"• {q}")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>"
    "Built with ❤️ using LangChain, OpenAI, and Streamlit</p>",
    unsafe_allow_html=True
)