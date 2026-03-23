"""RAG (Retrieval-Augmented Generation) service."""

import logging
from typing import List, Dict, Optional

from src.embeddings import get_embedding, EmbeddingService
from src.vector_store import VectorStore, Document
from src.document_loader import load_knowledge_base
from src.llm_service import LLMService
from config import Config

logger = logging.getLogger(__name__)


RAG_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.
Use the context to answer the user's question accurately and concisely.
If the context doesn't contain enough information to answer the question, say so honestly.
Always be helpful and provide clear, well-structured answers."""


class RAGService:
    """Service for RAG-based question answering."""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm_service = LLMService()
        self.embedding_service = EmbeddingService()
        self._initialized = False
    
    def initialize(self, force_reload: bool = False):
        """Initialize the RAG system by loading and indexing documents."""
        
        if self._initialized and not force_reload:
            doc_count = self.vector_store.get_document_count()
            if doc_count > 0:
                logger.info(f"RAG already initialized with {doc_count} documents")
                return
        
        logger.info("Initializing RAG system...")
        
        if force_reload:
            self.vector_store.clear()
        
        chunks = load_knowledge_base()
        
        if not chunks:
            logger.warning("No documents found in knowledge base")
            return
        
        texts = [chunk[0] for chunk in chunks]
        embeddings = self.embedding_service.embed_batch(texts)
        
        documents = []
        for (content, source, chunk_idx), embedding in zip(chunks, embeddings):
            documents.append((content, source, chunk_idx, embedding))
        
        self.vector_store.add_documents_batch(documents)
        
        self._initialized = True
        logger.info(f"RAG initialized with {len(documents)} document chunks")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Document]:
        """Retrieve relevant documents for a query."""
        query_embedding = get_embedding(query)
        return self.vector_store.search(query_embedding, top_k)
    
    async def ask(self, query: str, history: List[Dict[str, str]] = None,
                  include_sources: bool = True) -> Dict:
        """
        Answer a question using RAG.
        
        Returns:
            Dict with 'answer' and optionally 'sources'
        """
        relevant_docs = self.retrieve(query)
        
        if not relevant_docs:
            return {
                "answer": "I couldn't find any relevant information in my knowledge base to answer your question.",
                "sources": []
            }
        
        context = "\n\n---\n\n".join([
            f"[Source: {doc.source}]\n{doc.content}" 
            for doc in relevant_docs
        ])
        
        if history:
            answer = await self.llm_service.generate_with_history(
                prompt=query,
                history=history,
                system_prompt=RAG_SYSTEM_PROMPT,
                context=context
            )
        else:
            answer = await self.llm_service.generate(
                prompt=query,
                system_prompt=RAG_SYSTEM_PROMPT,
                context=context
            )
        
        result = {"answer": answer}
        
        if include_sources:
            sources = list(set(doc.source for doc in relevant_docs))
            result["sources"] = sources
        
        return result
    
    def get_stats(self) -> Dict:
        """Get statistics about the RAG system."""
        return {
            "document_count": self.vector_store.get_document_count(),
            "sources": self.vector_store.get_sources(),
            "embedding_model": Config.EMBEDDING_MODEL,
            "llm_provider": Config.LLM_PROVIDER
        }
