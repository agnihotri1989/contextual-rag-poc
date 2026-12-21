from typing import Literal
from pydantic import BaseModel, Field

# Ek simple label/tag jo batata hai ki chunk bina context ke save hua hai ("raw") ya context jodkar ("contextual").
IndexMode = Literal["raw", "contextual"]

# Chat history ka ek message — kisne bola ("user" ya "assistant")
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

# Ek document tukde (chunk) ka poora record
class ContextualChunk(BaseModel):
    chunk_id: str
    mode: IndexMode
    # original text, jaisa document se kata gaya tha.
    raw_text: str
    # LLM ne jo 1–2 line ka context joda (raw mode mein yeh khaali "" rehta hai).
    context_prefix: str = ""
    # final text jo search/vector database mein save hota hai (context_prefix + raw_text).
    indexed_text: str


class TransformedQuery(BaseModel):
    """LLM hamesha isi strict JSON format mein rewritten query dega."""
    # poori, self-contained search query (bina purani chat padhe bhi samajh aa jaye).
    standalone_query: str = Field(
        description="Chat history ke basis par poori, self-contained search query"
    )
    # 1 line mein explanation ki LLM ne kaunsa pronoun ("usme", "iska", "woh") kis cheez se replace kiya.
    reasoning: str = Field(
        description="1 line mein batayein ki kaunsa pronoun ya reference resolve kiya gaya"
    )

# Search chalane ke baad jo ek matching result wapas aata hai:
class SearchHit(BaseModel):
    chunk_id: str
    # "raw" search se mila ya "contextual" se.
    mode: IndexMode
    # match kitna strong hai (jitna zyada score, utna relevant result).
    score: float
    indexed_text: str