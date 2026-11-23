import os
import asyncio
import dotenv

from langchain_core.tools import BaseTool, tool
from langchain_community.tools import TavilySearchResults
from pydantic import BaseModel, Field
import logging
from uuid import UUID

logger = logging.getLogger("uvicorn.error")

dotenv.load_dotenv()


class RetrieveContextInput(BaseModel):
    """Accept search text/count only; conversation scope is supplied by the backend."""

    model_config = {"extra": "forbid"}
    query: str = Field(
        min_length=1, max_length=8000, description="Text to find in this chat's ready documents."
    )
    k_returns: int = Field(default=4, ge=1, le=20, description="Maximum relevant chunks to return.")


def create_retrieval_tool(conversation_id: UUID) -> BaseTool:
    """Bind document search to one server-selected conversation before exposing it to the model.

    Args:
        conversation_id: Chat UUID from the validated request/run context, never
            from model-generated arguments. A missing/invalid scope is rejected.

    Returns:
        LangChain tool accepting only query/k_returns and returning context plus
        citation IDs. Backend errors return a generic message, never an unscoped search.

    Raises:
        ValueError: If conversation_id is not a UUID.
    """
    if not isinstance(conversation_id, UUID):
        raise ValueError("Document retrieval requires a conversation UUID")

    @tool(
        "retrieve_context", args_schema=RetrieveContextInput, response_format="content_and_artifact"
    )
    async def retrieve_context(query: str, k_returns: int = 4) -> tuple[str, dict]:
        """Search ready documents uploaded in this conversation for relevant context.

        Args:
            query: Text to match against ready document chunks in the bound chat.
            k_returns: Maximum chunks to return, from one to twenty.

        Returns:
            Context text and a citation artifact containing document UUIDs and
            original filenames. Return empty context when no ready documents match.
        """
        from src.backend.database.session import async_session_maker
        from src.backend.indexing.resources import get_document_vector_index
        from src.backend.indexing.retrieval import ConversationRetriever

        try:
            retriever = ConversationRetriever(async_session_maker, get_document_vector_index())
            documents = await retriever.search(conversation_id, query, limit=k_returns)
            source_ids = list(
                dict.fromkeys(document.metadata["source_file_id"] for document in documents)
            )
            context = "\n\n".join(
                f"Source: {document.metadata['source']}\nContent: {document.page_content}"
                for document in documents
            )
            return context, {
                "source_file_ids": source_ids,
                "raw_documents": [
                    {"source": document.metadata["source"], "content": document.page_content}
                    for document in documents
                ],
            }
        except Exception as error:
            logger.error(
                "Document retrieval failed conversation_id=%s exception_type=%s",
                conversation_id,
                type(error).__name__,
            )
            return "Document search is temporarily unavailable.", {}

    return retrieve_context


@tool
async def tavily_search(query: str, max_results: int = 5) -> str:
    """
    Searches the internet for the given query and returns live web results
    including titles, text snippets, and source links.

    Use a higher 'max_results' (up to 10) if the query requires deep, comprehensive
    research or cross-referencing multiple viewpoints.
    """
    tavily_key = os.getenv("TAVILY_KEY")
    if not tavily_key:
        logger.info("Web search unavailable reason=missing_credentials")
        return "Error: Web search engine is currently unconfigured. Missing API credentials."

    try:
        # FIX: Explicitly passing the key into the tool constructor so it actually gets used!
        search_tool = TavilySearchResults(
            tavily_api_key=tavily_key, max_results=min(max(max_results, 1), 10)
        )

        results = await asyncio.wait_for(search_tool.ainvoke({"query": query}), timeout=15.0)

        if not results:
            return f"Search completed, but no relevant results were found for: '{query}'"

        formatted_results = []
        for i, res in enumerate(results, start=1):
            title = res.get("title", f"Web Result {i}")
            snippet = res.get("content", "(No snippet text available)")
            link = res.get("url", "(No link available)")

            result_block = f"Title: {title}\nSnippet: {snippet}\nLink: {link}"
            formatted_results.append(result_block)

        final_output = "\n\n---\n\n".join(formatted_results)
        logger.info("Web search completed result_count=%s", len(formatted_results))

        return final_output[:12000]

    except Exception as error:
        logger.error("Web search failed exception_type=%s", type(error).__name__)
        return "Web search is temporarily unavailable."


@tool
async def fetch_web_page(url: str) -> str:
    """Read a public HTTP(S) text page, excluding private networks and oversized responses.

    Args:
        url: Public article/documentation URL; ports 80/443 only, no URL credentials.

    Returns:
        Bounded readable text or a safe error message. Redirects/DNS answers are
        checked before each connection; no private IP, proxy credentials, cookies
        or raw network exception text is exposed to the model.
    """
    from src.backend.operations.web_fetch import WebFetchPolicyError, fetch_public_web_page

    try:
        return await fetch_public_web_page(url)
    except WebFetchPolicyError:
        return "This URL or response is blocked by the public-web access policy."
    except asyncio.TimeoutError:
        return "The web page request timed out."
    except Exception as error:
        logger.error("Web fetch failed exception_type=%s", type(error).__name__)
        return "The web page is temporarily unavailable."
