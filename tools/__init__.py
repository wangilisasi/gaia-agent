"""Tools module - exports all tools for the agent."""
from tools.math import multiply, add, subtract, divide, modulus
from tools.wiki_search import wiki_search
from tools.web_search import web_search
from tools.arxiv_search import arxiv_search

__all__ = [
    "multiply",
    "add", 
    "subtract",
    "divide",
    "modulus",
    "wiki_search",
    "web_search",
    "arxiv_search",
]
