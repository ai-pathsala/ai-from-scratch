import os

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_tavily import TavilySearch


load_dotenv()


search = TavilySearch(
    max_results=5
)


@tool
def web_search(query: str):
    """
    Search the internet for current information.
    """

    try:
        result = search.invoke(query)

        return result

    except Exception as e:
        return f"Search failed: {str(e)}"