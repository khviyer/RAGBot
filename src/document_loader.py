"""Document loading and chunking for the knowledge base."""

import os
import logging
from typing import List, Tuple
from pathlib import Path

from config import Config

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """Split text into overlapping chunks."""
    chunk_size = chunk_size or Config.CHUNK_SIZE
    overlap = overlap or Config.CHUNK_OVERLAP
    
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            last_period = text.rfind('.', start, end)
            last_newline = text.rfind('\n', start, end)
            break_point = max(last_period, last_newline)
            
            if break_point > start:
                end = break_point + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap if end < len(text) else len(text)
    
    return chunks


def load_markdown_file(file_path: str) -> Tuple[str, str]:
    """Load a markdown file and return its content and filename."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    filename = os.path.basename(file_path)
    return content, filename


def load_knowledge_base(kb_path: str = None) -> List[Tuple[str, str, int]]:
    """
    Load all documents from the knowledge base directory.
    
    Returns:
        List of tuples: (chunk_content, source_filename, chunk_index)
    """
    kb_path = kb_path or Config.KNOWLEDGE_BASE_PATH
    
    if not os.path.exists(kb_path):
        logger.warning(f"Knowledge base path does not exist: {kb_path}")
        return []
    
    all_chunks = []
    
    for file_path in Path(kb_path).glob("*.md"):
        try:
            content, filename = load_markdown_file(str(file_path))
            chunks = chunk_text(content)
            
            for idx, chunk in enumerate(chunks):
                all_chunks.append((chunk, filename, idx))
            
            logger.info(f"Loaded {len(chunks)} chunks from {filename}")
        
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
    
    for file_path in Path(kb_path).glob("*.txt"):
        try:
            content, filename = load_markdown_file(str(file_path))
            chunks = chunk_text(content)
            
            for idx, chunk in enumerate(chunks):
                all_chunks.append((chunk, filename, idx))
            
            logger.info(f"Loaded {len(chunks)} chunks from {filename}")
        
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
    
    logger.info(f"Total chunks loaded: {len(all_chunks)}")
    return all_chunks
