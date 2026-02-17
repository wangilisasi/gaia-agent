"""Web search tool using Tavily."""
from langchain_core.tools import tool
from langchain_tavily import TavilySearch


@tool
def web_search(query: str) -> str:
    """Search Tavily for a query and return maximum 3 results.
    
    Args:
        query: The search query."""
    response = TavilySearch(max_results=3).invoke({"query": query})
    # Handle both dict response with "results" key and direct list response
    if isinstance(response, dict):
        search_docs = response.get("results", [])
    else:
        search_docs = response if isinstance(response, list) else []
    
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document source="{doc["url"]}"/>\n{doc["content"]}\n</Document>'
            for doc in search_docs
        ])
    return {"web_results": formatted_search_docs}
