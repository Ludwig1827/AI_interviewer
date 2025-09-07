import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List
from pydantic import BaseModel
import asyncio
import time

logger = logging.getLogger(__name__)


class AgentConfig(BaseModel):
    name: str
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1000
    timeout_seconds: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0


class AgentMetrics(BaseModel):
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_response_time: float = 0.0
    average_response_time: float = 0.0
    
    def record_request(self, success: bool, response_time: float):
        self.total_requests += 1
        self.total_response_time += response_time
        
        if success:
            self.successful_requests += 1
        else:
            self.failed_requests += 1
            
        self.average_response_time = self.total_response_time / self.total_requests


class BaseAgent(ABC):
    def __init__(self, config: AgentConfig):
        self.config = config
        self.metrics = AgentMetrics()
        self.logger = logging.getLogger(f"{__name__}.{config.name}")
        
    @abstractmethod
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        pass
    
    async def execute_with_retry(self, operation, *args, **kwargs) -> Any:
        last_exception = None
        
        for attempt in range(self.config.max_retries):
            try:
                start_time = time.time()
                result = await operation(*args, **kwargs)
                response_time = time.time() - start_time
                
                self.metrics.record_request(True, response_time)
                self.logger.info(f"Operation succeeded on attempt {attempt + 1}")
                return result
                
            except Exception as e:
                response_time = time.time() - start_time
                self.metrics.record_request(False, response_time)
                last_exception = e
                
                self.logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (2 ** attempt))
        
        self.logger.error(f"All {self.config.max_retries} attempts failed")
        raise last_exception
    
    def get_metrics(self) -> AgentMetrics:
        return self.metrics
    
    def reset_metrics(self) -> None:
        self.metrics = AgentMetrics()