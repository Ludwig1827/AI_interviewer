import asyncio
import logging
import traceback
from functools import wraps
from typing import Any, Callable, Optional, Dict
from enum import Enum

logger = logging.getLogger(__name__)


class ErrorType(str, Enum):
    LLM_API_ERROR = "llm_api_error"
    VALIDATION_ERROR = "validation_error"
    TIMEOUT_ERROR = "timeout_error"
    NETWORK_ERROR = "network_error"
    PARSING_ERROR = "parsing_error"
    CONFIGURATION_ERROR = "configuration_error"
    USER_INPUT_ERROR = "user_input_error"
    SYSTEM_ERROR = "system_error"


class InterviewError(Exception):
    """Base exception for interview system errors"""
    def __init__(self, message: str, error_type: ErrorType, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.error_type = error_type
        self.details = details or {}
        self.timestamp = None


class ErrorHandler:
    def __init__(self, telemetry_collector=None):
        self.telemetry_collector = telemetry_collector
        self.error_counts: Dict[ErrorType, int] = {}
    
    def handle_error(self, error: Exception, context: Optional[Dict[str, Any]] = None) -> InterviewError:
        """Convert and log errors appropriately"""
        context = context or {}
        
        # Determine error type
        error_type = self._classify_error(error)
        
        # Create interview error
        interview_error = InterviewError(
            message=str(error),
            error_type=error_type,
            details={
                "original_error": type(error).__name__,
                "context": context,
                "traceback": traceback.format_exc()
            }
        )
        
        # Log error
        self._log_error(interview_error, error)
        
        # Update telemetry
        if self.telemetry_collector:
            self.telemetry_collector.record_event("error", {
                "error_type": error_type.value,
                "message": str(error),
                "context": context
            })
        
        # Track error counts
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
        
        return interview_error
    
    def _classify_error(self, error: Exception) -> ErrorType:
        """Classify error into appropriate type"""
        error_name = type(error).__name__.lower()
        
        if "timeout" in error_name:
            return ErrorType.TIMEOUT_ERROR
        elif "validation" in error_name or "pydantic" in error_name:
            return ErrorType.VALIDATION_ERROR
        elif "json" in error_name or "parse" in error_name:
            return ErrorType.PARSING_ERROR
        elif "openai" in error_name or "anthropic" in error_name or "api" in error_name:
            return ErrorType.LLM_API_ERROR
        elif "connection" in error_name or "network" in error_name:
            return ErrorType.NETWORK_ERROR
        elif "config" in error_name or "environment" in error_name:
            return ErrorType.CONFIGURATION_ERROR
        else:
            return ErrorType.SYSTEM_ERROR
    
    def _log_error(self, interview_error: InterviewError, original_error: Exception):
        """Log error with appropriate level"""
        if interview_error.error_type in [ErrorType.SYSTEM_ERROR, ErrorType.LLM_API_ERROR]:
            logger.error(f"{interview_error.error_type.value}: {interview_error.message}", 
                        exc_info=original_error)
        else:
            logger.warning(f"{interview_error.error_type.value}: {interview_error.message}")
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of errors encountered"""
        return {
            "total_errors": sum(self.error_counts.values()),
            "error_breakdown": dict(self.error_counts),
            "most_common_error": max(self.error_counts, key=self.error_counts.get) if self.error_counts else None
        }


def with_error_handling(error_handler: ErrorHandler, context: Optional[Dict[str, Any]] = None):
    """Decorator to add error handling to functions"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                interview_error = error_handler.handle_error(e, context)
                raise interview_error
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                interview_error = error_handler.handle_error(e, context)
                raise interview_error
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    
    return decorator


# Utility functions for common error scenarios
def validate_api_key(api_key: Optional[str], service: str) -> None:
    """Validate API key is present"""
    if not api_key:
        raise InterviewError(
            f"{service} API key is required but not provided",
            ErrorType.CONFIGURATION_ERROR,
            {"service": service}
        )


def validate_file_path(file_path: str) -> None:
    """Validate file exists and is readable"""
    from pathlib import Path
    
    path = Path(file_path)
    if not path.exists():
        raise InterviewError(
            f"File not found: {file_path}",
            ErrorType.USER_INPUT_ERROR,
            {"file_path": file_path}
        )
    
    if not path.is_file():
        raise InterviewError(
            f"Path is not a file: {file_path}",
            ErrorType.USER_INPUT_ERROR,
            {"file_path": file_path}
        )


def handle_llm_response_error(response_text: str, expected_format: str) -> InterviewError:
    """Handle LLM response parsing errors"""
    return InterviewError(
        f"Failed to parse LLM response. Expected {expected_format}, got: {response_text[:100]}...",
        ErrorType.PARSING_ERROR,
        {"response_text": response_text, "expected_format": expected_format}
    )