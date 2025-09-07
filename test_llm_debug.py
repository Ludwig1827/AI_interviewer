#!/usr/bin/env python3
"""
Debug script to test LLM functionality
"""

import asyncio
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.utils.llm_client import LLMClient
from src.utils.config import load_config
from src.utils.logger import setup_logger

async def test_llm():
    print("[DEBUG] Testing LLM connection and functionality...")
    
    # Load configuration
    config = load_config()
    logger = setup_logger()
    
    print(f"[CONFIG] API Key configured: {'Yes' if config['openai_api_key'] else 'No'}")
    print(f"[CONFIG] Model: {config['model']}")
    print(f"[CONFIG] Temperature: {config['temperature']}")
    
    try:
        # Initialize LLM client
        llm_client = LLMClient(
            api_key=config["openai_api_key"],
            model=config["model"]
        )
        print("[SUCCESS] LLM client initialized successfully")
        
        # Test simple response
        print("\n[TEST] Testing simple response...")
        simple_response = await llm_client.generate_response(
            [{"role": "user", "content": "Say 'Hello, World!' and the current time."}],
            temperature=0.7,
            max_tokens=100
        )
        print(f"[RESPONSE] Simple response: {simple_response}")
        
        # Test structured response (like evaluation format)
        print("\n[TEST] Testing structured response...")
        response_format = {
            "overall_score": "number",
            "feedback": "string",
            "test_success": "boolean"
        }
        
        structured_response = await llm_client.generate_structured_response(
            [{"role": "user", "content": "Generate a test evaluation with overall_score=7.5, feedback='Good test response', and test_success=true"}],
            response_format,
            temperature=0.3
        )
        print(f"[RESPONSE] Structured response: {structured_response}")
        
        if structured_response.get("test_success"):
            print("[SUCCESS] LLM is working correctly!")
            return True
        else:
            print("[ERROR] LLM response format issue")
            return False
            
    except Exception as e:
        print(f"[ERROR] LLM test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    result = asyncio.run(test_llm())
    if result:
        print("\n[SUCCESS] LLM functionality verified!")
    else:
        print("\n[FAILURE] LLM functionality failed!")