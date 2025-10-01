from openai import OpenAI
from typing import List, Dict, Any
import os
import logging
from .database import VectorDatabase

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self, openai_api_key: str = None):
        self.vector_db = VectorDatabase()
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        logger.info(f"OpenAI API Key set: {bool(api_key)}")
        
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
            
        self.client = OpenAI(api_key=api_key)
    
    def add_documents(self, documents: List[str], metadata: List[Dict] = None):
        """Add documents to the knowledge base"""
        return self.vector_db.add_documents(documents, metadata)
    
    def query(self, question: str, chat_history: List[Dict] = None) -> Dict[str, Any]:
        """Query the RAG system"""
        try:
            logger.info(f"Processing question: {question}")
            
            # Search for relevant documents
            search_results = self.vector_db.search_similar(question, n_results=3)
            logger.info(f"Found {len(search_results['documents'][0]) if search_results['documents'] else 0} relevant documents")
            
            if not search_results['documents'] or not search_results['documents'][0]:
                return {
                    "answer": "I couldn't find any relevant information in the provided documents to answer your question.",
                    "source_documents": [],
                    "confidence": 0.0
                }
            
            # Combine context from relevant documents
            context = "\n\n".join(search_results['documents'][0])
            logger.info(f"Context length: {len(context)} characters")
            
            # Create the prompt with context
            prompt = f"""Use the following pieces of context to answer the question at the end. 
            If you don't know the answer based on the provided context, just say that you don't know. 
            Don't try to make up an answer.

            Context: {context}

            Question: {question}

            Answer based on the context:"""
            
            # Get response from OpenAI directly
            logger.info("Calling OpenAI API...")
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            logger.info("Received response from OpenAI")
            
            # Calculate confidence
            confidence = self._calculate_confidence(search_results['distances'][0])
            
            return {
                "answer": response.choices[0].message.content.strip(),
                "source_documents": [
                    {
                        "content": doc,
                        "metadata": meta
                    }
                    for doc, meta in zip(
                        search_results['documents'][0], 
                        search_results['metadatas'][0]
                    )
                ],
                "confidence": confidence
            }
            
        except Exception as e:
            logger.error(f"Error in RAG query: {str(e)}")
            return {
                "answer": f"I encountered an error while processing your question: {str(e)}",
                "source_documents": [],
                "confidence": 0.0
            }
    
    def _calculate_confidence(self, distances: List[float]) -> float:
        """Calculate confidence score based on similarity distances"""
        if not distances:
            return 0.0
        
        similarities = [1 - distance for distance in distances]
        avg_similarity = sum(similarities) / len(similarities)
        return min(avg_similarity * 2, 1.0)