import os

from dotenv import load_dotenv
from tavily import TavilyClient

from crewai.tools import tool


load_dotenv()


TAVILY_API_KEY = os.getenv(
    "TAVILY_API_KEY"
)


@tool("web_search")
def web_search(query: str) -> str:

    """
    Search the web using Tavily and return
    relevant search results.
    """

    if not TAVILY_API_KEY:

        return (
            "TAVILY_API_KEY is not configured."
        )

    try:

        client = TavilyClient(
            api_key=TAVILY_API_KEY
        )

        response = client.search(
            query=query,
            max_results=5
        )

        results = response.get(
            "results",
            []
        )

        if not results:

            return "No search results found."

        output = []

        for result in results:

            title = result.get(
                "title",
                ""
            )

            content = result.get(
                "content",
                ""
            )

            url = result.get(
                "url",
                ""
            )

            output.append(
                f"""
Title: {title}

Content: {content}

URL: {url}
"""
            )

        return "\n".join(output)

    except Exception as e:

        return f"Search error: {str(e)}"