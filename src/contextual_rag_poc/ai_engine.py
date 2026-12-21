from dotenv import load_dotenv
from google import genai
from google.genai import types
from contextual_rag_poc.schemas import ChatTurn, TransformedQuery

load_dotenv()

LLM_MODEL = "gemini-3.5-flash-lite"
_client = genai.Client()

def add_chunk_context(full_document: str, raw_chunk: str) -> str:
    """
    Contextual Retrieval (Index Time):
    Poore document ke hisaab se chunk ke liye 1-2 sentence ka short context prefix banata hai.
    """
    prompt = (
        f"<document>\n{full_document}\n</document>\n\n"
        f"<chunk>\n{raw_chunk}\n</chunk>\n\n"
        "Is chunk ko poore document ke context mein samjhane ke liye sirf 1-2 short sentences "
        "likho (plan/section ka naam aur year zaroor mention karo) taaki search recall improve ho. "
        "Sirf context likho, koi extra greeting nahi."
    )
    response = _client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (response.text or "").strip()

def transform_query(history: list[ChatTurn], latest_question: str) -> TransformedQuery:
    """
    Query Transformation (Query Time):
    Multi-turn chat history aur naye follow-up sawal ko ek standalone search query mein badalta hai.
    """
    history_text = "\n".join(f"{turn.role.upper()}: {turn.content}" for turn in history)
    prompt = (
        "Tum ek Multi-Turn RAG Query Rewriter ho.\n"
        "Chat history aur user ke latest follow-up question ko padh kar ek standalone, "
        "self-contained search query banao jisme saare pronouns ('usme', 'iska', 'woh', 'it') "
        "clear nouns se replace ho chuke hon.\n\n"
        f"Chat History:\n{history_text}\n\n"
        f"Latest User Question: {latest_question}"
    )
    response = _client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TransformedQuery,
            temperature=0.0,
        ),
    )
    return TransformedQuery.model_validate_json(response.text)