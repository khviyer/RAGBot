# 🤖 GenAI Telegram Bot

A lightweight Telegram bot that combines **RAG (Retrieval-Augmented Generation)** for question answering and **Vision AI** for image description.

## ✨ Features

### 📚 RAG System (Option A)
- Question answering from a knowledge base of markdown documents
- Semantic search using sentence-transformers embeddings
- SQLite-based vector storage for efficient retrieval
- Source attribution for answers

### 🖼️ Image Description (Option B)
- Image captioning using BLIP model
- Automatic tag/keyword generation
- Supports photos and image documents

### 🎯 Optional Enhancements (Implemented)
- ✅ **Message history awareness** - Maintains last 3 interactions per user
- ✅ **Query caching** - Cached embeddings for repeated queries
- ✅ **Source snippets** - Shows which documents were used in RAG responses
- ✅ **Summarize command** - Summarize last image or chat interaction

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Telegram Bot                             │
│                    (python-telegram-bot)                     │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│   RAG Service   │     │ Vision Service  │
│                 │     │                 │
│ ┌─────────────┐ │     │ ┌─────────────┐ │
│ │  Embeddings │ │     │ │    BLIP     │ │
│ │ (MiniLM-L6) │ │     │ │   Model     │ │
│ └──────┬──────┘ │     │ └─────────────┘ │
│        ▼        │     │                 │
│ ┌─────────────┐ │     └─────────────────┘
│ │Vector Store │ │
│ │  (SQLite)   │ │
│ └──────┬──────┘ │
│        ▼        │
│ ┌─────────────┐ │
│ │ LLM Service │ │
│ │(OpenAI/     │ │
│ │ Ollama)     │ │
│ └─────────────┘ │
└─────────────────┘
```

## 📁 Project Structure

```
Take_Home_Task/
├── bot.py                 # Main Telegram bot entry point
├── config.py              # Configuration management
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variables template
├── README.md              # This file
├── data/                  # SQLite database storage
├── knowledge_base/        # Markdown documents for RAG
│   ├── tech_faq.md
│   ├── company_policies.md
│   ├── recipes.md
│   ├── python_tips.md
│   └── health_wellness.md
└── src/
    ├── __init__.py
    ├── embeddings.py      # Embedding generation service
    ├── vector_store.py    # SQLite vector storage
    ├── document_loader.py # Document chunking and loading
    ├── llm_service.py     # LLM integration (OpenAI/Ollama)
    ├── rag_service.py     # RAG orchestration
    ├── vision_service.py  # Image description service
    └── user_history.py    # User conversation history
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Telegram Bot Token (from [@BotFather](https://t.me/BotFather))
- OpenAI API Key OR local Ollama installation

### Installation

1. **Clone and navigate to the project:**
   ```bash
   cd Take_Home_Task
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your tokens
   ```

5. **Run the bot:**
   ```bash
   python bot.py
   ```

### Using Docker Compose

```yaml
# docker-compose.yml
version: '3.8'
services:
  genai-bot:
    build: .
    env_file:
      - .env
    volumes:
      - ./data:/app/data
      - ./knowledge_base:/app/knowledge_base
    restart: unless-stopped
```

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["python", "bot.py"]
```

## ⚙️ Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `TELEGRAM_BOT_TOKEN` | Your Telegram bot token | Required |
| `OPENAI_API_KEY` | OpenAI API key | Required if using OpenAI |
| `LLM_PROVIDER` | `openai` or `ollama` | `openai` |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama model name | `llama3` |
| `EMBEDDING_MODEL` | Sentence-transformer model | `all-MiniLM-L6-v2` |
| `VISION_MODEL` | HuggingFace vision model | `Salesforce/blip-image-captioning-base` |

### Using Local Ollama (Free Alternative)

1. Install [Ollama](https://ollama.ai)
2. Pull a model: `ollama pull llama3`
3. Set in `.env`:
   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=llama3
   ```

## 🎮 Bot Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome message and introduction |
| `/help` | Show all available commands |
| `/ask <question>` | Ask a question using RAG |
| `/image` | Prompt to upload an image |
| `/summarize` | Summarize last interaction |
| `/clear` | Clear conversation history |
| `/stats` | Show system statistics |

**Image Upload:** Simply send any image to the bot for automatic description.

## 🧠 Models Used

### Embeddings
- **Model:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Dimension:** 384
- **Why:** Fast, lightweight, good quality for semantic search
- **Runs:** Locally (no API needed)

### LLM (for RAG responses)
- **OpenAI:** `gpt-3.5-turbo` (default)
- **Ollama:** `llama3`, `mistral`, `phi-3` (local alternatives)
- **Why:** Balance of quality and cost/speed

### Vision
- **Model:** `Salesforce/blip-image-captioning-base`
- **Why:** Open-source, runs locally, good caption quality
- **Runs:** Locally (no API needed)

## 📊 Knowledge Base

The bot comes with 5 sample documents:

1. **tech_faq.md** - AI/ML concepts
2. **company_policies.md** - Sample company policies
3. **recipes.md** - Quick recipes
4. **python_tips.md** - Python programming tips
5. **health_wellness.md** - Health and wellness guide

### Adding Your Own Documents

1. Add `.md` or `.txt` files to `knowledge_base/`
2. Restart the bot (documents are indexed on startup)

## 🔧 Technical Details

### RAG Pipeline
1. Documents are chunked (500 chars, 50 overlap)
2. Chunks embedded using sentence-transformers
3. Embeddings stored in SQLite
4. Query embedded and compared via cosine similarity
5. Top-k chunks retrieved and sent to LLM with prompt

### Caching
- Embedding cache using `@lru_cache` (100 entries)
- Prevents re-embedding repeated queries

### User History
- Last 3 interactions stored per user
- Passed to LLM for context-aware responses

## 📈 Performance Considerations

- **First load:** ~10-30s (loading models)
- **RAG query:** ~1-3s (embedding + LLM)
- **Image description:** ~2-5s (depends on hardware)
- **Memory:** ~2-4GB (with vision model loaded)

### Optimization Tips
- Use GPU if available (CUDA)
- Vision model loads lazily (only when first image received)
- Consider smaller models for resource-constrained environments

## 🧪 Testing

```bash
# Test embedding service
python -c "from src.embeddings import EmbeddingService; e = EmbeddingService(); print(e.embed('test')[:5])"

# Test RAG service
python -c "from src.rag_service import RAGService; r = RAGService(); r.initialize(); print(r.get_stats())"
```

## 📝 License

MIT License - Feel free to use and modify.

## 🙏 Acknowledgments

- [python-telegram-bot](https://github.com/python-telegram-bot/python-telegram-bot)
- [sentence-transformers](https://www.sbert.net/)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [BLIP](https://github.com/salesforce/BLIP)
