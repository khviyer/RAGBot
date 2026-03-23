"""Configuration management for the GenAI Bot."""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration."""
    
    # Telegram
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
    
    # LLM Provider
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # "openai" or "ollama"
    
    # OpenAI
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    
    # Ollama (local LLM)
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
    
    # Embeddings
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2
    
    # Vision
    VISION_MODEL = os.getenv("VISION_MODEL", "Salesforce/blip-image-captioning-base")
    
    # RAG Settings
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    TOP_K_RESULTS = 3
    
    # Database
    DB_PATH = os.path.join(os.path.dirname(__file__), "data", "vectors.db")
    
    # Knowledge Base
    KNOWLEDGE_BASE_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base")
    
    # Cache Settings
    CACHE_ENABLED = True
    MAX_CACHE_SIZE = 100
    
    # Message History
    MAX_HISTORY_PER_USER = 3
