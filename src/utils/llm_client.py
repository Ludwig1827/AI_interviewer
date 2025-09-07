import asyncio
from typing import Dict, Any, Optional, List
import openai
from openai import OpenAI
import os
import logging

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.client = OpenAI(api_key=self.api_key)
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
    
    async def generate_response(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> str:
        try:
            response = await asyncio.to_thread(
                self.client.chat.completions.create,
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )
            
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty response from LLM")
                
            return content.strip()
            
        except Exception as e:
            logger.error(f"LLM request failed: {str(e)}")
            raise
    
    async def generate_structured_response(
        self,
        messages: List[Dict[str, str]], 
        response_format: Dict[str, Any],
        temperature: float = 0.3,
        **kwargs
    ) -> Dict[str, Any]:
        try:
            import json
            
            system_prompt = {
                "role": "system",
                "content": f"You must respond with valid JSON matching this exact format: {json.dumps(response_format)}"
            }
            
            structured_messages = [system_prompt] + messages
            
            response_text = await self.generate_response(
                structured_messages,
                temperature=temperature,
                **kwargs
            )
            
            try:
                return json.loads(response_text)
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON response: {response_text}")
                raise ValueError(f"LLM returned invalid JSON: {str(e)}")
                
        except Exception as e:
            logger.error(f"Structured LLM request failed: {str(e)}")
            raise