"""LLM service for generating responses (OpenAI or Ollama)."""

import logging
import aiohttp
from typing import List, Dict, Optional

from openai import AsyncOpenAI

from config import Config

logger = logging.getLogger(__name__)


class LLMService:
    """Service for interacting with LLM providers."""
    
    def __init__(self):
        self.provider = Config.LLM_PROVIDER
        
        if self.provider == "openai":
            self.client = AsyncOpenAI(api_key=Config.OPENAI_API_KEY)
            self.model = Config.OPENAI_MODEL
        else:
            self.ollama_url = Config.OLLAMA_BASE_URL
            self.model = Config.OLLAMA_MODEL
    
    async def generate(self, prompt: str, system_prompt: str = None, 
                       context: str = None) -> str:
        """Generate a response from the LLM."""
        
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}"
        else:
            full_prompt = prompt
        
        messages.append({"role": "user", "content": full_prompt})
        
        if self.provider == "openai":
            return await self._generate_openai(messages)
        else:
            return await self._generate_ollama(messages)
    
    async def _generate_openai(self, messages: List[Dict]) -> str:
        """Generate response using OpenAI API."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
    
    async def _generate_ollama(self, messages: List[Dict]) -> str:
        """Generate response using Ollama API."""
        try:
            async with aiohttp.ClientSession() as session:
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "stream": False
                }
                
                async with session.post(
                    f"{self.ollama_url}/api/chat",
                    json=payload
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"Ollama error: {error_text}")
                    
                    data = await response.json()
                    return data["message"]["content"]
        
        except aiohttp.ClientError as e:
            logger.error(f"Ollama connection error: {e}")
            raise Exception("Could not connect to Ollama. Is it running?")
    
    async def generate_with_history(self, prompt: str, 
                                    history: List[Dict[str, str]],
                                    system_prompt: str = None,
                                    context: str = None) -> str:
        """Generate response with conversation history."""
        
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        for msg in history:
            messages.append(msg)
        
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}"
        else:
            full_prompt = prompt
        
        messages.append({"role": "user", "content": full_prompt})
        
        if self.provider == "openai":
            return await self._generate_openai(messages)
        else:
            return await self._generate_ollama(messages)
