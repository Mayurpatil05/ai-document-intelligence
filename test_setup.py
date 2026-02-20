"""
Test script for AI Document Intelligence System
Run this to verify your setup is working correctly
"""

import sys
import os

def check_ollama():
    """Check if Ollama is installed and running"""
    print("Checking Ollama...")
    try:
        import subprocess
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ Ollama is installed and running")
            print("\nAvailable models:")
            print(result.stdout)
            return True
        else:
            print("✗ Ollama is not running")
            print("Run: ollama serve")
            return False
    except FileNotFoundError:
        print("✗ Ollama is not installed")
        print("Install from: https://ollama.com/download")
        return False

def check_dependencies():
    """Check if all Python dependencies are installed"""
    print("\nChecking Python dependencies...")
    
    required = {
        'langchain': 'langchain',
        'langchain_community': 'langchain_community',
        'chromadb': 'chromadb',
        'sentence_transformers': 'sentence_transformers',
        'pypdf': 'pypdf',
        'streamlit': 'streamlit',
        'faiss': 'faiss',
        'ollama': 'ollama'
    }
    
    missing = []
    
    for package, import_name in required.items():
        try:
            # Try different import variations
            if import_name == 'faiss':
                try:
                    __import__('faiss')
                except ImportError:
                    __import__('faiss-cpu')
            else:
                __import__(import_name)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n✗ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All dependencies installed!")
        return True

def check_models():
    """Check if required models are available"""
    print("\nChecking for Llama 3.2 model...")
    try:
        import subprocess
        result = subprocess.run(['ollama', 'list'], capture_output=True, text=True)
        
        if 'llama3.2' in result.stdout or 'llama3.2:3b' in result.stdout:
            print("✓ Llama 3.2 model found")
            return True
        else:
            print("✗ Llama 3.2 model not found")
            print("Run: ollama pull llama3.2:3b")
            return False
    except:
        return False

def test_basic_functionality():
    """Test basic RAG functionality"""
    print("\n" + "="*60)
    print("TESTING BASIC FUNCTIONALITY")
    print("="*60)
    
    try:
        # Create a sample text file
        print("\n1. Creating sample document...")
        sample_text = """
        Artificial Intelligence (AI) is intelligence demonstrated by machines, 
        as opposed to natural intelligence displayed by animals including humans. 
        AI research has been defined as the field of study of intelligent agents, 
        which refers to any system that perceives its environment and takes actions 
        that maximize its chance of achieving its goals.
        
        Machine Learning is a subset of AI that provides systems the ability to 
        automatically learn and improve from experience without being explicitly programmed.
        """
        
        os.makedirs('data', exist_ok=True)
        with open('data/sample.txt', 'w') as f:
            f.write(sample_text)
        print("✓ Sample document created")
        
        # Import and test
        print("\n2. Importing RAG system...")
        from rag_system import DocumentIntelligence
        print("✓ Import successful")
        
        print("\n3. Initializing system...")
        doc_ai = DocumentIntelligence(model_name="llama3.2:3b")
        print("✓ System initialized")
        
        print("\n4. Processing document...")
        num_chunks = doc_ai.process_and_index('data/sample.txt')
        print(f"✓ Document processed ({num_chunks} chunks)")
        
        print("\n5. Testing query...")
        result = doc_ai.query("What is AI?")
        print("\nQuestion: What is AI?")
        print(f"Answer: {result['answer']}")
        print(f"Sources: {len(result['source_documents'])} chunks retrieved")
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def detailed_import_check():
    """Detailed check of sentence_transformers"""
    print("\n" + "="*60)
    print("DETAILED PACKAGE CHECK")
    print("="*60)
    
    try:
        print("\nTrying to import sentence_transformers...")
        import sentence_transformers
        print(f"✓ sentence_transformers version: {sentence_transformers.__version__}")
        
        print("\nTrying to import SentenceTransformer class...")
        from sentence_transformers import SentenceTransformer
        print("✓ SentenceTransformer class imported")
        
        print("\nTrying to load a model...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✓ Model loaded successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        print("\nTrying alternative installation...")
        print("Run these commands:")
        print("  pip uninstall sentence-transformers -y")
        print("  pip install sentence-transformers==2.2.2")
        return False

def main():
    print("="*60)
    print("AI DOCUMENT INTELLIGENCE - SYSTEM CHECK")
    print("="*60 + "\n")
    
    checks = []
    
    checks.append(("Ollama", check_ollama()))
    checks.append(("Dependencies", check_dependencies()))
    checks.append(("Models", check_models()))
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    all_passed = True
    for name, result in checks:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{name:20} {status}")
        if not result:
            all_passed = False
    
    # If dependencies failed, do detailed check
    if not checks[1][1]:
        print("\nRunning detailed package check...")
        detailed_import_check()
    
    if all_passed:
        print("\n✓ System ready! You can now run the application.")
        print("\nTo start the app, run:")
        print("  streamlit run app.py")
        
        # Ask if user wants to test functionality
        test = input("\nWould you like to run a functionality test? (y/n): ")
        if test.lower() == 'y':
            test_basic_functionality()
    else:
        print("\n✗ Some checks failed. See details above.")
        print("\nIf only sentence_transformers fails but you can import it,")
        print("you can safely ignore this and run: streamlit run app.py")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()