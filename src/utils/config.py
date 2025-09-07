import os
from typing import Dict, Any
from dotenv import load_dotenv

def load_config() -> Dict[str, Any]:
    load_dotenv(override=True)
    
    return {
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY"),
        "log_level": os.getenv("LOG_LEVEL", "INFO"),
        "model": os.getenv("MODEL", "gpt-4o-mini"),
        "temperature": float(os.getenv("TEMPERATURE", "0.7")),
        "max_tokens": int(os.getenv("MAX_TOKENS", "1000")),
        "timeout": int(os.getenv("TIMEOUT_SECONDS", "30")),
        "max_retries": int(os.getenv("MAX_RETRIES", "3"))
    }