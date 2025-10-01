from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
from typing import List
import tempfile

# Import from current package using relative imports
from .models import QueryRequest, QueryResponse, HealthResponse, DocumentUpload
from .rag import RAGSystem

app = FastAPI(title="Document Q&A Bot", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag_system = RAGSystem()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        vector_db_count=rag_system.vector_db.get_document_count()
    )

@app.post("/upload-text", response_model=dict)
async def upload_text_document(document: DocumentUpload):
    """Upload text document content"""
    try:
        doc_id = rag_system.add_documents([document.content], [{"name": document.document_name}])
        return {"message": "Document uploaded successfully", "document_id": doc_id[0]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading document: {str(e)}")

@app.post("/upload-file")
async def upload_file_document(file: UploadFile = File(...)):
    """Upload file document (PDF, TXT, DOCX)"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        # Extract text based on file type
        text_content = extract_text_from_file(temp_file_path, file.content_type)
        
        # Add to vector database
        doc_id = rag_system.add_documents(
            [text_content], 
            [{"name": file.filename, "type": file.content_type}]
        )
        
        # Clean up
        os.unlink(temp_file_path)
        
        return {"message": "File uploaded successfully", "document_id": doc_id[0]}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the document database"""
    try:
        result = rag_system.query(request.question, request.chat_history)
        return QueryResponse(
            answer=result["answer"],
            source_documents=result["source_documents"],
            confidence=result["confidence"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.delete("/clear-documents")
async def clear_all_documents():
    """Clear all documents from the database"""
    try:
        rag_system.vector_db.clear_database()
        return {"message": "All documents cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing documents: {str(e)}")

def extract_text_from_file(file_path: str, content_type: str) -> str:
    """Extract text from various file formats"""
    if content_type == "text/plain":
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    elif content_type == "application/pdf":
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    elif content_type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", 
                         "application/msword"]:
        from docx import Document
        doc = Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs])
    
    else:
        raise ValueError(f"Unsupported file type: {content_type}")

@app.get("/")
async def root():
    return {"message": "Document Q&A Bot API", "version": "1.0.0"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)