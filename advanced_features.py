from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

class AdvancedDocumentAI:
    def __init__(self, doc_intelligence):
        self.doc_intelligence = doc_intelligence
        self.llm = doc_intelligence.llm
    
    def summarize_document(self, documents):
        """Generate document summary using direct LLM approach"""
        print("Generating summary...")
        
        # Extract text from all document chunks
        all_text = "\n\n".join([doc.page_content for doc in documents])
        
        # If text is too long, truncate to avoid context issues
        max_chars = 8000
        if len(all_text) > max_chars:
            all_text = all_text[:max_chars] + "\n\n[Content truncated for processing...]"
        
        prompt_template = """You are a helpful AI assistant. Please provide a comprehensive summary of the following document content. 
Focus on the main ideas, key points, and important details.

Document Content:
{text}

Please provide a clear and concise summary (3-5 paragraphs):"""
        
        prompt = PromptTemplate(template=prompt_template, input_variables=["text"])
        chain = LLMChain(llm=self.llm, prompt=prompt)
        
        summary = chain.run(text=all_text)
        return summary
    
    def extract_key_points(self, text: str):
        """Extract key points from text"""
        print("Extracting key points...")
        
        # Truncate if too long
        max_chars = 6000
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[Content truncated...]"
        
        template = """You are a helpful AI assistant. Please extract the main key points from the following text and present them as a clear numbered list.

Text:
{text}

Please provide the key points as a numbered list:"""
        
        prompt = PromptTemplate(template=template, input_variables=["text"])
        chain = LLMChain(llm=self.llm, prompt=prompt)
        
        result = chain.run(text=text)
        return result
    
    def compare_documents(self, query: str):
        """Compare information across documents"""
        print(f"Comparing documents for: {query}")
        
        # Get relevant chunks
        retriever = self.doc_intelligence.vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )
        docs = retriever.get_relevant_documents(query)
        
        context = "\n\n".join([doc.page_content for doc in docs])
        
        template = """Based on the following information from multiple sources, 
        provide a comparative analysis for the query: {query}

Information:
{context}

Comparative Analysis:"""
        
        prompt = PromptTemplate(
            template=template, 
            input_variables=["query", "context"]
        )
        chain = LLMChain(llm=self.llm, prompt=prompt)
        
        result = chain.run(query=query, context=context)
        return result
    
    def answer_with_reasoning(self, question: str):
        """Answer question with step-by-step reasoning"""
        print(f"Answering with reasoning: {question}")
        
        retriever = self.doc_intelligence.vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )
        docs = retriever.get_relevant_documents(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        template = """Answer the following question using the provided context.
        Show your reasoning step by step.

Context:
{context}

Question: {question}

Step-by-step reasoning and answer:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        chain = LLMChain(llm=self.llm, prompt=prompt)
        
        result = chain.run(context=context, question=question)
        return result