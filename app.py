import streamlit as st
from rag_system import DocumentIntelligence, MultiDocumentRAG
from advanced_features import AdvancedDocumentAI
import os
import time

st.set_page_config(page_title="AI Document Intelligence", layout="wide", page_icon="🤖")

# Initialize session state
if 'doc_system' not in st.session_state:
    st.session_state.doc_system = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'indexed_files' not in st.session_state:
    st.session_state.indexed_files = []
if 'processing_complete' not in st.session_state:
    st.session_state.processing_complete = False
if 'summary_result' not in st.session_state:
    st.session_state.summary_result = None
if 'keypoints_result' not in st.session_state:
    st.session_state.keypoints_result = None
if 'current_topic' not in st.session_state:
    st.session_state.current_topic = ""
if 'summary_generating' not in st.session_state:
    st.session_state.summary_generating = False
if 'keypoints_generating' not in st.session_state:
    st.session_state.keypoints_generating = False

# Title and description
st.title('🤖 AI Document Intelligence System')
st.markdown('**Powered by RAG (Retrieval-Augmented Generation) + Local LLM**')
st.markdown('---')

# Sidebar
with st.sidebar:
    st.header('⚙️ Configuration')
    
    model_choice = st.selectbox(
        'Select LLM Model',
        ['llama3.2:3b', 'mistral', 'llama2'],
        help="Make sure the model is pulled via Ollama first"
    )
    
    st.divider()
    
    st.header('📄 Document Upload')
    st.markdown('Upload PDF or TXT files to analyze')
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="You can upload multiple documents at once",
        key='file_uploader'
    )
    
    if uploaded_files:
        current_files = [f.name for f in uploaded_files]
        
        if 'last_uploaded_files' not in st.session_state:
            st.session_state.last_uploaded_files = []
        
        if current_files != st.session_state.last_uploaded_files:
            st.session_state.last_uploaded_files = current_files
            st.info(f"📄 {len(uploaded_files)} file(s) ready. Click 'Index Documents' to process.")
    
    if st.button('🚀 Index Documents', type='primary', use_container_width=True):
        if uploaded_files:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text('Creating data directory...')
                os.makedirs('data', exist_ok=True)
                progress_bar.progress(10)
                
                # Save uploaded files
                status_text.text('Saving uploaded files...')
                file_paths = []
                for i, uploaded_file in enumerate(uploaded_files):
                    file_path = os.path.join('data', uploaded_file.name)
                    with open(file_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    file_paths.append(file_path)
                progress_bar.progress(30)
                
                # Initialize and index
                status_text.text('Initializing AI system...')
                multi_rag = MultiDocumentRAG(model_name=model_choice)
                progress_bar.progress(50)
                
                status_text.text('Processing and indexing documents...')
                num_chunks = multi_rag.add_documents(file_paths)
                progress_bar.progress(90)
                
                st.session_state.doc_system = multi_rag
                st.session_state.indexed_files = [f.name for f in uploaded_files]
                st.session_state.processing_complete = True
                st.session_state.last_uploaded_files = [f.name for f in uploaded_files]
                
                # Clear everything when re-indexing
                st.session_state.chat_history = []
                st.session_state.summary_result = None
                st.session_state.keypoints_result = None
                
                progress_bar.progress(100)
                status_text.empty()
                progress_bar.empty()
                
                st.success(f'✅ Successfully indexed {len(file_paths)} documents!')
                st.info(f'📊 Created {num_chunks} searchable chunks')
                time.sleep(1)
                st.rerun()
                
            except Exception as e:
                progress_bar.empty()
                status_text.empty()
                st.error(f'❌ Error: {str(e)}')
                st.info('💡 Make sure Ollama is running: `ollama serve`')
        else:
            st.warning('⚠️ Please upload at least one document')
    
    if st.session_state.indexed_files:
        st.divider()
        st.success('📚 **Currently Indexed Documents:**')
        for file in st.session_state.indexed_files:
            st.markdown(f'- {file}')
        
        if uploaded_files:
            current_files = [f.name for f in uploaded_files]
            if set(current_files) != set(st.session_state.indexed_files):
                st.warning('⚠️ **Document list changed!** Click "Index Documents" to update.')
    
    st.divider()
    
    if st.button('🗑️ Clear All', use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.doc_system = None
        st.session_state.indexed_files = []
        st.session_state.processing_complete = False
        st.session_state.summary_result = None
        st.session_state.keypoints_result = None
        st.rerun()
    
    st.divider()
    
    st.markdown('### ℹ️ How to Use')
    st.markdown("""
    1. Upload PDF/TXT files
    2. Click "Index Documents"
    3. Generate Summary/Key Points
    4. Chat with your documents!
    """)

# Main content area
if not st.session_state.processing_complete:
    # Welcome screen
    st.markdown("""
    ### Welcome to AI Document Intelligence! 👋
    
    This system uses **Retrieval-Augmented Generation (RAG)** to help you:
    - 💬 Ask questions about your documents
    - 📝 Generate summaries
    - 🎯 Extract key points
    
    #### Getting Started:
    1. Make sure Ollama is running (run `ollama serve` in terminal)
    2. Upload your documents using the sidebar
    3. Click "Index Documents"
    4. Start using the features!
    
    #### 🆓 Completely Free
    - Uses local Ollama LLM (no API costs)
    - HuggingFace embeddings (free)
    - Runs on your machine (privacy-first)
    """)
    
    with st.expander('🔧 Troubleshooting'):
        st.markdown("""
        **If you get errors:**
        
        1. **Ollama not running:**
           ```bash
           ollama serve
           ```
        
        2. **Model not found:**
           ```bash
           ollama pull llama3.2:3b
           ```
        
        3. **Check available models:**
           ```bash
           ollama list
           ```
        """)

else:
    # ============================================================
    # SECTION 1: DOCUMENT SUMMARY
    # ============================================================
    st.header('📝 Document Summary')
    st.markdown('Generate a concise summary of your documents')
    
    col1, col2 = st.columns([1, 4])
    with col1:
        summary_btn = st.button('✨ Generate Summary', type='primary', use_container_width=True, key='summary_btn')
    
    with col2:
        if st.session_state.summary_generating:
            st.info('⏳ Generating summary... Please wait 30-60 seconds...')
    
    if summary_btn:
        st.session_state.summary_generating = True
        st.rerun()
    
    # Generate summary if flag is set
    if st.session_state.summary_generating and not st.session_state.summary_result:
        with st.spinner('🤖 AI is analyzing your documents and generating summary...'):
            try:
                # Get documents
                all_docs = st.session_state.doc_system.doc_intelligence.vectorstore.similarity_search("", k=15)
                
                if not all_docs or len(all_docs) == 0:
                    st.error("No documents found. Please re-index your documents.")
                    st.session_state.summary_generating = False
                else:
                    # Generate summary
                    advanced_ai = AdvancedDocumentAI(st.session_state.doc_system.doc_intelligence)
                    summary = advanced_ai.summarize_document(all_docs)
                    
                    # Store in session state
                    st.session_state.summary_result = summary
                    st.session_state.summary_generating = False
                    st.rerun()
                
            except Exception as e:
                st.error(f'Error: {str(e)}')
                st.session_state.summary_generating = False
    
    # Display summary if it exists
    if st.session_state.summary_result:
        st.info(st.session_state.summary_result)
        
        st.download_button(
            label="📥 Download Summary",
            data=st.session_state.summary_result,
            file_name="document_summary.txt",
            mime="text/plain",
            key='download_summary'
        )
    elif not st.session_state.summary_generating:
        st.write("👆 Click 'Generate Summary' to create a summary of your documents")
    
    st.markdown("---")
    
    # ============================================================
    # SECTION 2: KEY POINTS
    # ============================================================
    st.header('🎯 Extract Key Points')
    st.markdown('Extract the most important information from your documents')
    
    topic = st.text_input('Enter a specific topic (or leave blank for general points):', 
                         value=st.session_state.current_topic,
                         key='topic_input')
    
    col1, col2 = st.columns([1, 4])
    with col1:
        keypoints_btn = st.button('🔍 Extract Key Points', type='primary', use_container_width=True, key='keypoints_btn')
    
    with col2:
        if st.session_state.keypoints_generating:
            st.info('⏳ Extracting key points... Please wait 20-40 seconds...')
    
    if keypoints_btn:
        st.session_state.current_topic = topic
        st.session_state.keypoints_generating = True
        st.session_state.keypoints_result = None  # Clear old result
        st.rerun()
    
    # Generate key points if flag is set
    if st.session_state.keypoints_generating and not st.session_state.keypoints_result:
        with st.spinner('🤖 AI is extracting key points from your documents...'):
            try:
                if st.session_state.current_topic:
                    # Topic-specific key points
                    docs = st.session_state.doc_system.doc_intelligence.vectorstore.similarity_search(
                        st.session_state.current_topic, k=8
                    )
                    text = "\n".join([doc.page_content for doc in docs])
                else:
                    # General key points
                    docs = st.session_state.doc_system.doc_intelligence.vectorstore.similarity_search(
                        "main points important information key facts", k=10
                    )
                    text = "\n".join([doc.page_content for doc in docs])
                
                advanced_ai = AdvancedDocumentAI(st.session_state.doc_system.doc_intelligence)
                key_points = advanced_ai.extract_key_points(text)
                
                # Store in session state
                st.session_state.keypoints_result = key_points
                st.session_state.keypoints_generating = False
                st.rerun()
                
            except Exception as e:
                st.error(f'Error: {str(e)}')
                st.session_state.keypoints_generating = False
    
    # Display key points if they exist
    if st.session_state.keypoints_result:
        st.success(st.session_state.keypoints_result)
        
        st.download_button(
            label="📥 Download Key Points",
            data=st.session_state.keypoints_result,
            file_name="key_points.txt",
            mime="text/plain",
            key='download_keypoints'
        )
    elif not st.session_state.keypoints_generating:
        st.write("👆 Click 'Extract Key Points' to get important information from your documents")
    
    st.markdown("---")
    
    # ============================================================
    # SECTION 3: CHAT - AT THE BOTTOM
    # ============================================================
    st.header('💬 Chat with Your Documents')
    
    # Container for chat messages
    chat_container = st.container()
    
    with chat_container:
        if st.session_state.chat_history:
            for i, chat in enumerate(st.session_state.chat_history):
                with st.chat_message('user'):
                    st.write(chat['question'])
                
                with st.chat_message('assistant'):
                    st.write(chat['answer'])
                    
                    if chat.get('sources'):
                        with st.expander('📚 View Sources'):
                            for idx, source in enumerate(chat['sources'][:3], 1):
                                st.markdown(f'**Source {idx}:**')
                                st.text(source.page_content[:400] + "...")
        else:
            st.info('👇 Type your question below to start chatting with your documents!')
    
    # Chat input at the VERY BOTTOM
    user_question = st.chat_input('Ask a question about your documents...')
    
    # Process new question
    if user_question:
        # Show thinking indicator immediately
        with chat_container:
            with st.chat_message('user'):
                st.write(user_question)
            
            with st.chat_message('assistant'):
                with st.spinner('🤔 Thinking...'):
                    try:
                        # Generate response
                        result = st.session_state.doc_system.query(user_question)
                        
                        # Add to history
                        st.session_state.chat_history.append({
                            'question': user_question,
                            'answer': result['answer'],
                            'sources': result.get('source_documents', [])
                        })
                        
                        # Force refresh to show new message
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f'Error: {str(e)}')
                        st.info('💡 Make sure Ollama is running in the background')

# Footer
st.divider()
with st.expander('ℹ️ About This System'):
    st.markdown("""
    ### 🎯 AI Document Intelligence System
    
    **Architecture:**
    - **RAG (Retrieval-Augmented Generation)**: Combines document retrieval with LLM generation
    - **Vector Database**: FAISS for fast semantic search
    - **Embeddings**: HuggingFace sentence-transformers (all-MiniLM-L6-v2)
    - **LLM**: Local Ollama models (Llama 3.2, Mistral, etc.)
    
    **How It Works:**
    1. Documents are split into chunks
    2. Each chunk is converted to embeddings (vectors)
    3. Embeddings are stored in FAISS vector database
    4. When you ask a question:
       - Your question is converted to an embedding
       - Most similar chunks are retrieved
       - LLM generates answer using retrieved context
    
    **Privacy:**
    - Everything runs locally on your machine
    - No data sent to external APIs
    - Your documents stay private
    
    **Cost:**
    - 100% FREE
    - No API keys needed
    - No subscriptions
    
    **Technologies:**
    - LangChain - RAG framework
    - Ollama - Local LLM runtime
    - FAISS - Vector database
    - Streamlit - Web interface
    """)