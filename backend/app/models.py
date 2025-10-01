from pydantic import BaseModel
from typing import List, Optional

class DocumentUpload(BaseModel):
    document_name: str
    content: str

class QueryRequest(BaseModel):
    question: str
    chat_history: Optional[List[dict]] = None

class QueryResponse(BaseModel):
    answer: str
    source_documents: List[dict]
    confidence: float

class HealthResponse(BaseModel):
    status: str
    vector_db_count: int