"""Pydantic models for the direct workflow."""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime


class SummaryResult(BaseModel):
    """Result of text summarization."""
    
    summary: str = Field(..., description="Summarized text")
    character_count: int = Field(..., description="Character count of original text")
    summary_length: int = Field(..., description="Character count of summary")
    reduction_ratio: float = Field(..., description="Summary compression ratio")


class ClassificationResult(BaseModel):
    """Result of document classification."""
    
    document_type: str = Field(..., description="Classified document type")
    confidence: float = Field(..., description="Confidence score 0-1")
    category: str = Field(..., description="High-level category")
    subcategory: Optional[str] = Field(None, description="Optional subcategory")


class DocumentMetadata(BaseModel):
    """Extracted metadata from a document."""
    
    document_type: str = Field(..., description="Type of document")
    title: Optional[str] = Field(None, description="Document title if found")
    summary: Optional[str] = Field(None, description="Document summary if generated")
    classification: ClassificationResult = Field(..., description="Classification result")
    key_entities: List[str] = Field(default_factory=list, description="Extracted entities")
    metadata_fields: Dict[str, str] = Field(
        default_factory=dict, 
        description="Document-specific metadata"
    )
    text_length: int = Field(..., description="Total character count")
    processing_time_seconds: float = Field(..., description="Processing duration")
    extracted_at: datetime = Field(default_factory=datetime.now, description="Extraction timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "document_type": "CONTRACT",
                "title": "Software License Agreement",
                "summary": "This agreement covers licensing terms...",
                "classification": {
                    "document_type": "CONTRACT",
                    "confidence": 0.95,
                    "category": "LEGAL",
                    "subcategory": "LICENSE_AGREEMENT"
                },
                "key_entities": ["Company A", "Company B", "2024-01-01"],
                "metadata_fields": {
                    "parties": "Company A and Company B",
                    "effective_date": "2024-01-01",
                    "duration_years": "3"
                },
                "text_length": 5234,
                "processing_time_seconds": 0.45,
                "extracted_at": "2024-01-15T10:30:00"
            }
        }
