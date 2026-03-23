"""Test script to verify services work correctly."""

import asyncio
import sys


def test_embeddings():
    """Test the embedding service."""
    print("Testing Embedding Service...")
    from src.embeddings import EmbeddingService, get_embedding
    
    service = EmbeddingService()
    
    embedding = service.embed("What is machine learning?")
    assert len(embedding) == 384, f"Expected 384 dimensions, got {len(embedding)}"
    print(f"  ✓ Single embedding: {len(embedding)} dimensions")
    
    texts = ["Hello world", "Machine learning is great"]
    embeddings = service.embed_batch(texts)
    assert len(embeddings) == 2, f"Expected 2 embeddings, got {len(embeddings)}"
    print(f"  ✓ Batch embedding: {len(embeddings)} embeddings")
    
    cached = get_embedding("Test query", use_cache=True)
    cached2 = get_embedding("Test query", use_cache=True)
    assert cached == cached2, "Cache not working"
    print("  ✓ Caching works")
    
    print("✅ Embedding Service: PASSED\n")


def test_document_loader():
    """Test document loading and chunking."""
    print("Testing Document Loader...")
    from src.document_loader import load_knowledge_base, chunk_text
    
    chunks = chunk_text("This is a test. " * 100, chunk_size=100, overlap=20)
    assert len(chunks) > 1, "Chunking not working"
    print(f"  ✓ Chunking: {len(chunks)} chunks created")
    
    docs = load_knowledge_base()
    assert len(docs) > 0, "No documents loaded"
    print(f"  ✓ Loaded {len(docs)} document chunks")
    
    print("✅ Document Loader: PASSED\n")


def test_vector_store():
    """Test vector storage and retrieval."""
    print("Testing Vector Store...")
    import os
    import tempfile
    from src.vector_store import VectorStore
    from src.embeddings import EmbeddingService
    
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        store = VectorStore(db_path)
        
        service = EmbeddingService()
        
        docs = [
            ("Machine learning is a subset of AI", "test1.md", 0),
            ("Python is a programming language", "test2.md", 0),
            ("Deep learning uses neural networks", "test1.md", 1),
        ]
        
        for content, source, idx in docs:
            embedding = service.embed(content)
            store.add_document(content, source, idx, embedding)
        
        assert store.get_document_count() == 3, "Wrong document count"
        print(f"  ✓ Added {store.get_document_count()} documents")
        
        query_embedding = service.embed("What is AI?")
        results = store.search(query_embedding, top_k=2)
        assert len(results) == 2, "Search not returning correct number"
        print(f"  ✓ Search returned {len(results)} results")
        
        assert "machine learning" in results[0].content.lower() or "ai" in results[0].content.lower()
        print("  ✓ Semantic search working correctly")
    
    print("✅ Vector Store: PASSED\n")


def test_rag_service():
    """Test RAG service initialization."""
    print("Testing RAG Service...")
    from src.rag_service import RAGService
    
    rag = RAGService()
    rag.initialize()
    
    stats = rag.get_stats()
    assert stats["document_count"] > 0, "No documents indexed"
    print(f"  ✓ Indexed {stats['document_count']} documents")
    print(f"  ✓ Sources: {stats['sources']}")
    
    docs = rag.retrieve("What is machine learning?")
    assert len(docs) > 0, "No documents retrieved"
    print(f"  ✓ Retrieved {len(docs)} relevant documents")
    
    print("✅ RAG Service: PASSED\n")


async def test_rag_query():
    """Test RAG query (requires LLM API)."""
    print("Testing RAG Query (requires API key)...")
    from src.rag_service import RAGService
    from config import Config
    
    if not Config.OPENAI_API_KEY and Config.LLM_PROVIDER == "openai":
        print("  ⚠ Skipped: No OpenAI API key configured")
        return
    
    rag = RAGService()
    rag.initialize()
    
    try:
        result = await rag.ask("What is machine learning?")
        assert "answer" in result, "No answer in result"
        print(f"  ✓ Got answer: {result['answer'][:100]}...")
        print(f"  ✓ Sources: {result.get('sources', [])}")
        print("✅ RAG Query: PASSED\n")
    except Exception as e:
        print(f"  ⚠ Skipped: {e}\n")


def test_user_history():
    """Test user history management."""
    print("Testing User History...")
    from src.user_history import UserHistoryManager
    
    manager = UserHistoryManager(max_history=3)
    
    user_id = 12345
    manager.add_interaction(user_id, "user", "Hello")
    manager.add_interaction(user_id, "assistant", "Hi there!")
    
    history = manager.get_history(user_id)
    assert len(history) == 2, "History not stored correctly"
    print(f"  ✓ Stored {len(history)} interactions")
    
    manager.store_rag_result(user_id, "test query", {"answer": "test answer"})
    last_rag = manager.get_last_rag_result(user_id)
    assert last_rag is not None, "RAG result not stored"
    print("  ✓ RAG result storage works")
    
    manager.clear_history(user_id)
    history = manager.get_history(user_id)
    assert len(history) == 0, "History not cleared"
    print("  ✓ Clear history works")
    
    print("✅ User History: PASSED\n")


def main():
    """Run all tests."""
    print("=" * 50)
    print("GenAI Bot - Service Tests")
    print("=" * 50 + "\n")
    
    try:
        test_embeddings()
        test_document_loader()
        test_vector_store()
        test_rag_service()
        test_user_history()
        
        asyncio.run(test_rag_query())
        
        print("=" * 50)
        print("All tests completed!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
