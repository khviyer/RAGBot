"""Vector storage using SQLite with numpy for similarity search."""

import os
import json
import sqlite3
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

import numpy as np

from config import Config

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a document chunk with metadata."""
    id: int
    content: str
    source: str
    chunk_index: int
    embedding: Optional[List[float]] = None


class VectorStore:
    """SQLite-based vector store with cosine similarity search."""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or Config.DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()
    
    def _init_db(self):
        """Initialize the database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_source ON documents(source)
            """)
            conn.commit()
    
    def add_document(self, content: str, source: str, chunk_index: int, 
                     embedding: List[float]) -> int:
        """Add a document chunk with its embedding."""
        embedding_blob = np.array(embedding, dtype=np.float32).tobytes()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """INSERT INTO documents (content, source, chunk_index, embedding)
                   VALUES (?, ?, ?, ?)""",
                (content, source, chunk_index, embedding_blob)
            )
            conn.commit()
            return cursor.lastrowid
    
    def add_documents_batch(self, documents: List[Tuple[str, str, int, List[float]]]):
        """Add multiple documents in a batch."""
        with sqlite3.connect(self.db_path) as conn:
            for content, source, chunk_index, embedding in documents:
                embedding_blob = np.array(embedding, dtype=np.float32).tobytes()
                conn.execute(
                    """INSERT INTO documents (content, source, chunk_index, embedding)
                       VALUES (?, ?, ?, ?)""",
                    (content, source, chunk_index, embedding_blob)
                )
            conn.commit()
    
    def search(self, query_embedding: List[float], top_k: int = None) -> List[Document]:
        """Search for similar documents using cosine similarity."""
        top_k = top_k or Config.TOP_K_RESULTS
        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        
        if query_norm == 0:
            return []
        
        query_vec = query_vec / query_norm
        
        results = []
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT id, content, source, chunk_index, embedding FROM documents"
            )
            
            for row in cursor:
                doc_id, content, source, chunk_index, embedding_blob = row
                doc_vec = np.frombuffer(embedding_blob, dtype=np.float32)
                doc_norm = np.linalg.norm(doc_vec)
                
                if doc_norm == 0:
                    continue
                
                doc_vec = doc_vec / doc_norm
                similarity = np.dot(query_vec, doc_vec)
                
                results.append((similarity, Document(
                    id=doc_id,
                    content=content,
                    source=source,
                    chunk_index=chunk_index
                )))
        
        results.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in results[:top_k]]
    
    def get_document_count(self) -> int:
        """Get total number of documents in the store."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM documents")
            return cursor.fetchone()[0]
    
    def clear(self):
        """Clear all documents from the store."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM documents")
            conn.commit()
    
    def get_sources(self) -> List[str]:
        """Get list of unique sources."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT DISTINCT source FROM documents")
            return [row[0] for row in cursor]
