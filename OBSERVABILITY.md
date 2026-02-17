# Langfuse Observability Integration

## Overview

This integration adds full observability to your LangGraph agent using Langfuse's native LangChain `CallbackHandler`. Every agent run is traced with nested spans showing LLM calls, tool invocations, and node transitions.

---

## Files Changed

| File | Purpose |
|------|---------|
| `requirements.txt` | Added `langfuse>=3.0.0` dependency |
| `observability.py` | New file - Langfuse initialization and callback factory |
| `app.py` | Entry point - initializes observability and uses callbacks |

---

## Entry Point & Flow

```
app.py (startup)
    │
    ├── init_observability()      # Initialize Langfuse client
    ├── verify_setup()            # Verify connection to Langfuse
    │
    └── BasicAgent.__call__()     # On each question
            │
            ├── create_callback_handler()   # Create handler with user_id, tags, etc.
            │
            └── graph.invoke(..., config={"callbacks": [handler]})
                    │
                    └── Langfuse automatically traces:
                        ├── LLM calls (token usage, latency)
                        ├── Tool invocations (inputs/outputs)
                        ├── Retriever calls
                        └── Node transitions
```

---

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

Add to your `.env` file:

```bash
# Required - Get from https://cloud.langfuse.com -> Settings -> API Keys
LANGFUSE_PUBLIC_KEY=pk-lf-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
LANGFUSE_SECRET_KEY=sk-lf-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

# Optional - defaults to cloud.langfuse.com
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Run the App

```bash
python app.py
```

On startup you'll see:
```
📊 Initializing Observability...
✅ Langfuse observability initialized
✅ Langfuse connection verified
   Host: https://cloud.langfuse.com
   Traces will appear in Langfuse Dashboard > Traces
   Each trace shows: latency, token usage, cost, nested spans
```

---

## How It Works

### `observability.py`

```python
# Initialize once at startup
init_observability()

# Create trace config for each agent run
config = create_trace_config(
    user_id="user_123",           # Filter traces by user
    session_id="session_abc",     # Group related traces
    tags=["gaia", "production"],  # Filter by tags
    metadata={"task_id": "123"},  # Arbitrary metadata
    trace_name="gaia_agent_run",  # Name shown in UI
)

# Pass config to LangGraph (includes callback handler + metadata)
result = graph.invoke({"messages": messages}, config=config)
```

### `app.py`

**Startup (lines 327-334):**
```python
if __name__ == "__main__":
    # Initialize observability first
    init_observability()
    verify_setup()
    
    # Then launch Gradio
    demo.launch(...)
```

**Agent execution (lines 53-73):**
```python
def __call__(self, question, user_id=None, task_id=None, tags=None):
    # Create trace config with metadata
    config = create_trace_config(
        user_id=user_id,
        session_id=self.session_id,
        tags=tags or ["gaia", "langgraph"],
        metadata={"task_id": task_id},
        trace_name="gaia_agent_run",
    )
    
    # Execute with tracing
    result = self.graph.invoke({"messages": messages}, config=config)
```

---

## Viewing Traces

1. Go to [cloud.langfuse.com](https://cloud.langfuse.com)
2. Select your project
3. Click **Traces** in the sidebar
4. Each `gaia_agent_run` trace shows:
   - **Timeline** - Visual span hierarchy
   - **Latency** - Total and per-span timing
   - **Token Usage** - Input/output tokens per LLM call
   - **Cost** - Estimated cost (if model pricing configured)
   - **Inputs/Outputs** - Full data for each span

### Filtering Traces

Use the filters to find specific traces:
- **User ID** - Filter by user
- **Session ID** - Group conversation sessions
- **Tags** - Filter by `["gaia", "test"]`, `["gaia", "evaluation"]`, etc.
- **Metadata** - Search by `task_id` or other custom fields

---

## Trace Structure Example

```
gaia_agent_run (root trace)
├── retriever (span)
│   └── similarity_search (span)
├── assistant (span)
│   └── ChatGroq (LLM span)
│       ├── input_tokens: 1234
│       ├── output_tokens: 567
│       └── latency: 2.3s
├── tools (span)
│   └── web_search (tool span)
│       ├── input: {"query": "..."}
│       └── output: "..."
├── assistant (span)
│   └── ChatGroq (LLM span)
└── ... (loop continues until FINAL ANSWER)
```

---

## Disabling Observability

To run without tracing (e.g., in development), simply don't set the environment variables. The app will log a warning and continue:

```
⚠️  Observability initialization failed: ...
   Continuing without tracing (set LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY)
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `Langfuse connection failed` | Check API keys are correct |
| No traces appearing | Ensure `flush()` is called (happens on shutdown) |
| Missing token counts | Some models don't report usage; check LLM provider |
| Traces delayed | Langfuse batches sends; wait a few seconds |
