from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os
from typing import List
import pickle

class DocumentIntelligence:
    def __init__(self, model_name="llama3.2:3b"):
        """Initialize the RAG system with local LLM"""
        
        print("Initializing Document Intelligence System...")
        
        # Use free HuggingFace embeddings (no API key needed)
        print("Loading embeddings model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Use local Ollama LLM (completely free)
        print(f"Connecting to Ollama model: {model_name}")
        self.llm = Ollama(
            model=model_name,
            temperature=0.7
        )
        
        self.vectorstore = None
        self.qa_chain = None
        print("Initialization complete!")
        
    def load_documents(self, file_path: str):
        """Load documents from PDF or text file"""
        print(f"Loading document: {file_path}")
        
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith('.txt'):
            loader = TextLoader(file_path)
        else:
            raise ValueError("Unsupported file format. Use PDF or TXT.")
        
        documents = loader.load()
        print(f"Loaded {len(documents)} pages/sections")
        return documents
    
    def process_documents(self, documents):
        """Split documents into chunks"""
        print("Processing documents into chunks...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks")
        return chunks
    
    def create_vectorstore(self, chunks, save_path="vectorstore/faiss_index"):
        """Create and save vector store"""
        print("Creating vector store (this may take a minute)...")
        
        self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )
        
        # Save vectorstore
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.vectorstore.save_local(save_path)
        print(f"✓ Vector store saved to {save_path}")
    
    def load_vectorstore(self, load_path="vectorstore/faiss_index"):
        """Load existing vector store"""
        print(f"Loading vector store from {load_path}...")
        
        self.vectorstore = FAISS.load_local(
            load_path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print("✓ Vector store loaded successfully")
    
    def setup_qa_chain(self):
        """Setup the QA chain with custom prompt"""
        print("Setting up QA chain...")
        
        template = """You are an AI assistant helping users understand documents. 
        Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Be concise but informative.
        
        Context: {context}
        
        Question: {question}
        
        Helpful Answer:"""
        
        QA_PROMPT = PromptTemplate(
            template=template, 
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_kwargs={"k": 3}  # Retrieve top 3 relevant chunks
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": QA_PROMPT}
        )
        print("✓ QA chain ready!")
    
    def query(self, question: str):
        """Query the document"""
        if self.qa_chain is None:
            raise ValueError("QA chain not setup. Call setup_qa_chain() first.")
        
        print(f"\nProcessing query: {question}")
        result = self.qa_chain.invoke({"query": question})
        
        return {
            'answer': result['result'],
            'source_documents': result['source_documents']
        }
    
    def process_and_index(self, file_path: str):
        """Complete pipeline: load, process, and index documents"""
        print("\n" + "="*60)
        print("STARTING DOCUMENT PROCESSING PIPELINE")
        print("="*60 + "\n")
        
        # Load
        documents = self.load_documents(file_path)
        
        # Process
        chunks = self.process_documents(documents)
        
        # Create vector store
        self.create_vectorstore(chunks)
        
        # Setup QA
        self.setup_qa_chain()
        
        print("\n" + "="*60)
        print("✓ SYSTEM READY! You can now ask questions.")
        print("="*60 + "\n")
        
        return len(chunks)


class MultiDocumentRAG:
    """Handle multiple documents"""
    def __init__(self, model_name="llama3.2:3b"):
        self.doc_intelligence = DocumentIntelligence(model_name=model_name)
        self.indexed_files = []
    
    def add_documents(self, file_paths: List[str]):
        """Add multiple documents to the system"""
        all_chunks = []
        
        print(f"\nIndexing {len(file_paths)} documents...")
        
        for i, file_path in enumerate(file_paths, 1):
            print(f"\n[{i}/{len(file_paths)}] Processing {os.path.basename(file_path)}...")
            documents = self.doc_intelligence.load_documents(file_path)
            chunks = self.doc_intelligence.process_documents(documents)
            all_chunks.extend(chunks)
            self.indexed_files.append(os.path.basename(file_path))
        
        print(f"\n✓ Total chunks created: {len(all_chunks)}")
        self.doc_intelligence.create_vectorstore(all_chunks)
        self.doc_intelligence.setup_qa_chain()
        
        print(f"\n✓ Indexed files: {', '.join(self.indexed_files)}")
        
        return len(all_chunks)
    
    def query(self, question: str):
        """Query across all indexed documents"""
        return self.doc_intelligence.query(question)