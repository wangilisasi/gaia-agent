"""
Langfuse Observability Setup (Native LangChain Integration)

Uses Langfuse's CallbackHandler for automatic tracing of:
- LangChain/LangGraph runs
- LLM calls (with token usage)
- Tool invocations
- Retriever calls

Required environment variables:
- LANGFUSE_PUBLIC_KEY
- LANGFUSE_SECRET_KEY
- LANGFUSE_HOST (optional, defaults to https://cloud.langfuse.com)
"""

import os
from typing import Optional, Dict, Any, List

from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

# Global instances
_langfuse_client: Optional[Langfuse] = None
_callback_handler: Optional[CallbackHandler] = None
_initialized: bool = False


def init_observability() -> Langfuse:
    """
    Initialize Langfuse client globally.
    
    Call once at application startup.
    Idempotent - safe to call multiple times.
    
    Returns:
        Langfuse client instance
    """
    global _langfuse_client, _callback_handler, _initialized
    
    if _initialized:
        return _langfuse_client
    
    # Initialize Langfuse client (reads from env vars automatically)
    # Required: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
    # Optional: LANGFUSE_HOST (defaults to https://cloud.langfuse.com)
    _langfuse_client = get_client()
    _callback_handler = CallbackHandler()
    _initialized = True
    
    print("✅ Langfuse observability initialized")
    return _langfuse_client


def get_langfuse() -> Optional[Langfuse]:
    """Get the initialized Langfuse client."""
    return _langfuse_client


def get_callback_handler() -> Optional[CallbackHandler]:
    """Get the global CallbackHandler instance."""
    return _callback_handler


def create_trace_config(
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    trace_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create a config dict for graph.invoke() with Langfuse tracing.
    
    In Langfuse SDK v3, trace attributes are passed via config.metadata
    using special keys: langfuse_user_id, langfuse_session_id, etc.
    
    Args:
        user_id: User identifier for filtering/analytics
        session_id: Session identifier for grouping related traces
        tags: List of tags for filtering
        metadata: Arbitrary key-value metadata
        trace_name: Name for the trace (appears in Langfuse UI)
    
    Returns:
        Config dict to pass to graph.invoke()
    
    Usage:
        config = create_trace_config(
            user_id="user_123",
            session_id="session_abc",
            tags=["production"],
            metadata={"task_id": "task_1"},
        )
        result = graph.invoke({"messages": messages}, config=config)
    """
    if _callback_handler is None:
        raise RuntimeError("Observability not initialized. Call init_observability() first.")
    
    # Build metadata with Langfuse-specific keys
    trace_metadata = {}
    if user_id:
        trace_metadata["langfuse_user_id"] = user_id
    if session_id:
        trace_metadata["langfuse_session_id"] = session_id
    if tags:
        trace_metadata["langfuse_tags"] = tags
    if metadata:
        trace_metadata.update(metadata)
    
    config = {
        "callbacks": [_callback_handler],
        "run_name": trace_name,
    }
    
    if trace_metadata:
        config["metadata"] = trace_metadata
    
    return config


def shutdown_observability():
    """
    Flush and shutdown observability.
    
    Call at application shutdown to ensure all traces are sent.
    """
    global _langfuse_client, _initialized
    
    if _langfuse_client:
        _langfuse_client.flush()
        _langfuse_client.shutdown()
        _langfuse_client = None
    
    _initialized = False
    print("🛑 Observability shutdown complete")


def verify_setup() -> bool:
    """
    Verify Langfuse connection and print status.
    
    Returns:
        True if connection successful, False otherwise
    """
    if _langfuse_client is None:
        print("❌ Langfuse client not initialized")
        return False
    
    try:
        _langfuse_client.auth_check()
        print("✅ Langfuse connection verified")
        print(f"   Host: {os.getenv('LANGFUSE_HOST', 'https://cloud.langfuse.com')}")
        print("   Traces will appear in Langfuse Dashboard > Traces")
        print("   Each trace shows: latency, token usage, cost, nested spans")
        return True
    except Exception as e:
        print(f"❌ Langfuse connection failed: {e}")
        return False
