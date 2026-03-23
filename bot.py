"""Telegram Bot for GenAI - RAG and Image Description."""

import logging
import asyncio
from io import BytesIO

from telegram import Update, BotCommand
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters
)

from config import Config
from src.rag_service import RAGService
from src.vision_service import VisionService
from src.user_history import history_manager
from src.llm_service import LLMService

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

rag_service = RAGService()
vision_service = None
llm_service = LLMService()


def get_vision_service():
    """Lazy load vision service."""
    global vision_service
    if vision_service is None:
        vision_service = VisionService()
    return vision_service


HELP_MESSAGE = """🤖 *GenAI Bot - Help*

I can help you with two things:

*📚 RAG (Question Answering)*
Use `/ask <your question>` to ask questions about my knowledge base.
I have information about:
• Technology & AI concepts
• Company policies
• Recipes
• Python programming tips
• Health & wellness

*🖼️ Image Description*
Send me an image or use `/image` and then upload an image.
I'll provide:
• A descriptive caption
• Relevant tags/keywords

*📝 Other Commands*
• `/help` - Show this help message
• `/summarize` - Summarize your last interaction
• `/clear` - Clear your conversation history
• `/stats` - Show system statistics

*💡 Tips*
• I remember your last 3 interactions for context
• Source documents are shown with RAG answers
"""


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /start command."""
    user = update.effective_user
    welcome_message = f"""👋 Hello {user.first_name}!

Welcome to the *GenAI Bot*! I'm here to help you with:

🔹 *Question Answering* - Ask me anything from my knowledge base
🔹 *Image Description* - Send me images to describe

Type `/help` to see all available commands.

Let's get started! Try `/ask What is machine learning?` or send me an image!
"""
    await update.message.reply_text(welcome_message, parse_mode="Markdown")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /help command."""
    await update.message.reply_text(HELP_MESSAGE, parse_mode="Markdown")


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /ask command for RAG queries."""
    user_id = update.effective_user.id
    
    if not context.args:
        await update.message.reply_text(
            "❓ Please provide a question.\n\nUsage: `/ask <your question>`",
            parse_mode="Markdown"
        )
        return
    
    query = " ".join(context.args)
    
    thinking_msg = await update.message.reply_text("🔍 Searching knowledge base...")
    
    try:
        history = history_manager.get_history(user_id, as_messages=True)
        
        result = await rag_service.ask(query, history=history, include_sources=True)
        
        history_manager.add_interaction(user_id, "user", query, "rag")
        history_manager.add_interaction(user_id, "assistant", result["answer"], "rag")
        history_manager.store_rag_result(user_id, query, result)
        
        response = f"📚 *Answer:*\n\n{result['answer']}"
        
        if result.get("sources"):
            sources_text = ", ".join(result["sources"])
            response += f"\n\n📎 *Sources:* {sources_text}"
        
        await thinking_msg.edit_text(response, parse_mode="Markdown")
        
    except Exception as e:
        logger.error(f"Error in ask_command: {e}")
        await thinking_msg.edit_text(
            f"❌ Sorry, an error occurred: {str(e)}\n\nPlease try again later."
        )


async def image_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /image command."""
    await update.message.reply_text(
        "🖼️ Please send me an image to describe!\n\n"
        "Just upload a photo and I'll generate a caption and tags for it."
    )


async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle image uploads."""
    user_id = update.effective_user.id
    
    processing_msg = await update.message.reply_text("🔄 Processing image...")
    
    try:
        if update.message.photo:
            photo = update.message.photo[-1]
        elif update.message.document and update.message.document.mime_type.startswith("image/"):
            photo = update.message.document
        else:
            await processing_msg.edit_text("❌ Please send a valid image file.")
            return
        
        file = await context.bot.get_file(photo.file_id)
        
        image_bytes = BytesIO()
        await file.download_to_memory(image_bytes)
        image_data = image_bytes.getvalue()
        
        vs = get_vision_service()
        result = vs.describe_image(image_data)
        
        history_manager.store_image_result(user_id, result)
        history_manager.add_interaction(
            user_id, "user", "[Image uploaded]", "image"
        )
        history_manager.add_interaction(
            user_id, "assistant", f"Caption: {result['caption']}", "image"
        )
        
        tags_text = ", ".join(f"#{tag}" for tag in result["tags"])
        
        response = f"""🖼️ *Image Description*

📝 *Caption:*
{result['caption']}

🏷️ *Tags:*
{tags_text}
"""
        
        await processing_msg.edit_text(response, parse_mode="Markdown")
        
    except Exception as e:
        logger.error(f"Error in handle_image: {e}")
        await processing_msg.edit_text(
            f"❌ Sorry, I couldn't process that image: {str(e)}"
        )


async def summarize_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /summarize command."""
    user_id = update.effective_user.id
    
    last_image = history_manager.get_last_image_result(user_id)
    last_rag = history_manager.get_last_rag_result(user_id)
    
    if not last_image and not last_rag:
        await update.message.reply_text(
            "📝 No recent interactions to summarize.\n\n"
            "Try `/ask` to ask a question or send an image first!"
        )
        return
    
    summary_parts = []
    
    if last_image:
        summary_parts.append(
            f"🖼️ *Last Image:*\n"
            f"Caption: {last_image.get('caption', 'N/A')}\n"
            f"Tags: {', '.join(last_image.get('tags', []))}"
        )
    
    if last_rag:
        summary_parts.append(
            f"📚 *Last Question:*\n"
            f"Q: {last_rag.get('query', 'N/A')}\n"
            f"A: {last_rag.get('answer', 'N/A')[:200]}..."
        )
    
    response = "📋 *Summary of Recent Interactions*\n\n" + "\n\n".join(summary_parts)
    await update.message.reply_text(response, parse_mode="Markdown")


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /clear command."""
    user_id = update.effective_user.id
    history_manager.clear_history(user_id)
    await update.message.reply_text("🗑️ Your conversation history has been cleared.")


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /stats command."""
    stats = rag_service.get_stats()
    
    sources_list = "\n".join(f"  • {s}" for s in stats.get("sources", []))
    
    response = f"""📊 *System Statistics*

*RAG System:*
• Documents indexed: {stats.get('document_count', 0)}
• Embedding model: `{stats.get('embedding_model', 'N/A')}`
• LLM provider: `{stats.get('llm_provider', 'N/A')}`

*Knowledge Base Sources:*
{sources_list if sources_list else '  No documents loaded'}

*Vision System:*
• Model: `{Config.VISION_MODEL}`
"""
    await update.message.reply_text(response, parse_mode="Markdown")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle plain text messages."""
    await update.message.reply_text(
        "💡 *Tip:* Use commands to interact with me!\n\n"
        "• `/ask <question>` - Ask a question\n"
        "• `/help` - See all commands\n"
        "• Or just send me an image to describe!",
        parse_mode="Markdown"
    )


async def post_init(application: Application):
    """Initialize services after bot starts."""
    logger.info("Initializing RAG service...")
    rag_service.initialize()
    
    commands = [
        BotCommand("start", "Start the bot"),
        BotCommand("help", "Show help message"),
        BotCommand("ask", "Ask a question (RAG)"),
        BotCommand("image", "Describe an image"),
        BotCommand("summarize", "Summarize last interaction"),
        BotCommand("clear", "Clear conversation history"),
        BotCommand("stats", "Show system statistics"),
    ]
    await application.bot.set_my_commands(commands)
    logger.info("Bot initialized successfully!")


def main():
    """Run the bot."""
    if not Config.TELEGRAM_BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN not set!")
        print("Error: Please set TELEGRAM_BOT_TOKEN in your .env file")
        print("Get a token from @BotFather on Telegram")
        return
    
    application = (
        Application.builder()
        .token(Config.TELEGRAM_BOT_TOKEN)
        .post_init(post_init)
        .build()
    )
    
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("ask", ask_command))
    application.add_handler(CommandHandler("image", image_command))
    application.add_handler(CommandHandler("summarize", summarize_command))
    application.add_handler(CommandHandler("clear", clear_command))
    application.add_handler(CommandHandler("stats", stats_command))
    
    application.add_handler(
        MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image)
    )
    
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text)
    )
    
    logger.info("Starting bot...")
    print("🤖 Bot is starting...")
    print("Press Ctrl+C to stop")
    
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
