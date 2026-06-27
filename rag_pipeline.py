# rag_pipeline.py
# Core RAG (Retrieval-Augmented Generation) Pipeline

import os
from pathlib import Path
from typing import List
import pickle

from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load .env file
load_dotenv()

class FinanceRAGPipeline:
    """
    RAG Pipeline for financial document Q&A.
    
    What it does:
    1. Load documents (PDF/TXT)
    2. Split into chunks
    3. Create embeddings (convert to vectors)
    4. Store in FAISS (search engine)
    5. Generate answers using GPT
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model_name: str = "gpt-3.5-turbo",
        index_path: str = "faiss_index"
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            chunk_size: How many characters per chunk (1000 = ~200 words)
            chunk_overlap: How much overlap between chunks (maintains context)
            model_name: Which GPT model to use
            index_path: Where to save the vector database
        """
        print("🚀 Initializing FinanceRAG Pipeline...")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name
        self.index_path = index_path
        
        # Get API key from .env
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in .env file!")
        
        # Initialize embeddings (converts text to vectors)
        print("📊 Loading embeddings model...")
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=api_key
        )
        
        # Initialize LLM (Language Model - GPT)
        print(f"🤖 Using model: {model_name}")
        self.llm = ChatOpenAI(
            temperature=0.7,  # 0=deterministic, 1=creative
            model_name=model_name,
            openai_api_key=api_key
        )
        
        # These will be set later
        self.vector_store = None
        self.qa_chain = None
        
        print("✅ Pipeline initialized!\n")
    
    def load_documents(self, file_paths: List[str]) -> List:
        """
        Load documents from PDF or TXT files.
        
        What it does:
        - Reads PDF: Extracts text from each page
        - Reads TXT: Reads file content
        
        Args:
            file_paths: List of file paths ["file1.pdf", "file2.txt"]
            
        Returns:
            List of Document objects with content and metadata
        """
        print("📄 Loading documents...")
        documents = []
        
        for file_path in file_paths:
            print(f"  Reading: {file_path}")
            
            # Choose loader based on file type
            if file_path.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
                doc_type = "PDF"
            elif file_path.endswith('.txt'):
                loader = TextLoader(file_path)
                doc_type = "TXT"
            else:
                print(f"  ❌ Unsupported file type: {file_path}")
                continue
            
            try:
                docs = loader.load()
                documents.extend(docs)
                print(f"  ✅ Loaded {len(docs)} pages from {doc_type}")
            except Exception as e:
                print(f"  ❌ Error: {e}")
        
        print(f"✅ Total documents loaded: {len(documents)}\n")
        return documents
    
    def chunk_documents(self, documents: List) -> List:
        """
        Split large documents into smaller chunks.
        
        Why?
        - LLMs have token limits (~4K tokens for GPT-3.5)
        - Large documents exceed these limits
        - Small chunks improve search relevance
        - Overlap maintains context continuity
        
        Example:
        Before: [Page 1: 2000 chars | Page 2: 2000 chars]
        After:  [Chunk 1: 1000 chars | Chunk 2: 950 chars (200 overlap) | ...]
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of smaller chunked Document objects
        """
        print("✂️  Chunking documents...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]  # Try to split intelligently
        )
        
        chunks = text_splitter.split_documents(documents)
        
        print(f"  Original documents: {len(documents)}")
        print(f"  After chunking: {len(chunks)} chunks")
        print(f"  Chunk size: {self.chunk_size} characters")
        print(f"  Chunk overlap: {self.chunk_overlap} characters\n")
        
        return chunks
    
    def create_vector_store(self, chunks: List) -> FAISS:
        """
        Create searchable vector database from chunks.
        
        Process:
        1. Text → Embeddings (OpenAI API)
           "Apple revenue was $394B" → [0.123, -0.456, 0.789, ...] (1536 dims)
        2. Store in FAISS (local database)
           Can search millions of vectors in milliseconds
        
        Args:
            chunks: List of document chunks
            
        Returns:
            FAISS vector store (search-ready)
        """
        print("🧠 Creating embeddings...")
        print("  This sends text to OpenAI and gets back vectors")
        print("  Costs ~$0.02 per 1M tokens")
        
        # This makes API calls to OpenAI
        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )
        
        print(f"✅ Vector store created!")
        print(f"  Total vectors: {len(chunks)}")
        print(f"  Each vector: 1536 dimensions\n")
        
        return vector_store
    
    def save_index(self, vector_store: FAISS) -> None:
        """
        Save vector store to disk for future use.
        
        Why?
        - Don't re-embed documents every time
        - Save money on API calls
        - Instant loading next time
        
        Args:
            vector_store: FAISS index to save
        """
        print("💾 Saving vector index...")
        
        os.makedirs(self.index_path, exist_ok=True)
        vector_store.save_local(self.index_path)
        
        print(f"✅ Index saved to: {self.index_path}\n")
    
    def load_index(self) -> FAISS:
        """
        Load previously saved vector store.
        
        Why?
        - Instant (no re-embedding needed)
        - Free (no API calls)
        - Same as original
        
        Returns:
            Loaded FAISS vector store
        """
        print("📂 Loading saved index...")
        
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(
                f"Index not found at {self.index_path}\n"
                f"Process documents first!"
            )
        
        vector_store = FAISS.load_local(
            self.index_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        
        print(f"✅ Index loaded!\n")
        return vector_store
    
    def setup_qa_chain(self) -> None:
        """
        Create the final QA (Question-Answering) chain.
        
        The chain:
        1. Receives user question
        2. Searches vector store for relevant chunks
        3. Passes chunks + question to GPT
        4. GPT generates answer
        
        Args:
            None (uses self.vector_store)
        """
        print("🔗 Setting up QA chain...")
        
        if self.vector_store is None:
            raise ValueError(
                "Vector store not initialized!\n"
                "Call create_vector_store() first"
            )
        
        # Custom prompt for financial domain
        prompt_template = """You are a financial analyst AI. Answer the following question based ONLY on the provided document excerpts.

If the answer is not in the documents, say: "I don't have this information in the provided documents."

Always cite which document section you're referring to.

Context from documents:
{context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retriever (searches vector store)
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}  # Return top-3 most relevant chunks
        )
        
        # Create QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",  # "stuff" = pass all retrieved chunks to LLM
            retriever=retriever,
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True  # Return which chunks were used
        )
        
        print("✅ QA chain ready!\n")
    
    def query(self, question: str) -> dict:
        """
        Ask a question and get an answer.
        
        Process:
        1. Question → Embedding
        2. Search FAISS for similar vectors
        3. Get top-3 chunks
        4. Send to GPT with context
        5. GPT generates answer
        6. Return answer + source chunks
        
        Args:
            question: Your question about the documents
            
        Returns:
            {
                "answer": "The answer text...",
                "sources": [Document(...), Document(...), ...]
            }
        """
        if self.qa_chain is None:
            raise ValueError(
                "QA chain not initialized!\n"
                "Call setup_qa_chain() first"
            )
        
        print(f"🔍 Searching for: {question}\n")
        
        result = self.qa_chain({"query": question})
        
        return {
            "answer": result["result"],
            "sources": result["source_documents"]
        }
    
    def initialize_from_files(self, file_paths: List[str]) -> None:
        """
        All-in-one initialization.
        
        Does everything:
        1. Load documents
        2. Chunk documents
        3. Create embeddings
        4. Build vector store
        5. Save index
        6. Setup QA chain
        
        One function call does it all!
        
        Args:
            file_paths: List of PDF/TXT file paths
        """
        print("=" * 60)
        print("INITIALIZING FINANCERAG PIPELINE")
        print("=" * 60 + "\n")
        
        # Step 1: Load
        documents = self.load_documents(file_paths)
        
        if not documents:
            raise ValueError("No documents loaded!")
        
        # Step 2: Chunk
        chunks = self.chunk_documents(documents)
        
        # Step 3: Embed & Store
        self.vector_store = self.create_vector_store(chunks)
        
        # Step 4: Save
        self.save_index(self.vector_store)
        
        # Step 5: Setup chain
        self.setup_qa_chain()
        
        print("=" * 60)
        print("✅ PIPELINE READY!")
        print("=" * 60)
        print("\nYou can now ask questions!")
        print(f"Example: 'What was the main revenue source?'\n")