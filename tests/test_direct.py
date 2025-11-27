"""Tests for the direct workflow."""

import pytest
import json
from pathlib import Path
from direct_workflow.models import (
    DocumentMetadata,
    ClassificationResult,
    SummaryResult
)
from direct_workflow.direct_example import (
    load_pdf,
    extract_text,
    summarize_text,
    classify_document,
    extract_metadata,
    save_results,
    process_document_direct
)


@pytest.fixture
def sample_pdf():
    """Create a sample PDF file for testing."""
    path = Path("test_sample.pdf")
    path.write_bytes(b"PDF mock content for testing - CONTRACT")
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def output_dir(tmp_path):
    """Create a temporary output directory."""
    return str(tmp_path / "output")


class TestDirectWorkflow:
    """Tests for direct workflow functions."""
    
    def test_load_pdf_success(self, sample_pdf):
        """Test loading a PDF file."""
        result = load_pdf(str(sample_pdf))
        assert isinstance(result, bytes)
        assert len(result) > 0
    
    def test_load_pdf_not_found(self):
        """Test loading non-existent PDF."""
        with pytest.raises(FileNotFoundError):
            load_pdf("nonexistent.pdf")
    
    def test_extract_text(self, sample_pdf):
        """Test text extraction."""
        pdf_bytes = load_pdf(str(sample_pdf))
        text = extract_text(pdf_bytes)
        
        assert isinstance(text, str)
        assert len(text) > 0
        assert "CONTRACT" in text or "LICENSE" in text or "INVOICE" in text
    
    def test_summarize_text(self):
        """Test text summarization."""
        long_text = " ".join(["word"] * 200)  # Long enough to summarize
        result = summarize_text(long_text)
        
        assert isinstance(result, SummaryResult)
        assert result.character_count > 0
        assert result.summary_length > 0
        assert result.reduction_ratio > 0
        assert result.reduction_ratio <= 1
    
    def test_classify_document_contract(self):
        """Test classification of contract document."""
        text = "This is a LICENSE AGREEMENT contract"
        result = classify_document(text)
        
        assert isinstance(result, ClassificationResult)
        assert result.document_type == "CONTRACT"
        assert result.confidence > 0.8
    
    def test_classify_document_invoice(self):
        """Test classification of invoice document."""
        text = "INVOICE #12345 TOTAL AMOUNT: $1000"
        result = classify_document(text)
        
        assert result.document_type == "INVOICE"
        assert result.confidence > 0.8
    
    def test_classify_document_report(self):
        """Test classification of report document."""
        text = "QUARTERLY REPORT Q4 2023 Revenue: $8.5M"
        result = classify_document(text)
        
        assert result.document_type == "REPORT"
    
    def test_extract_metadata(self):
        """Test metadata extraction."""
        text = "SOFTWARE LICENSE between Company A and Company B"
        classification = ClassificationResult(
            document_type="CONTRACT",
            confidence=0.95,
            category="LEGAL",
            subcategory="LICENSE_AGREEMENT"
        )
        
        metadata = extract_metadata(text, classification)
        
        assert isinstance(metadata, dict)
        assert "parties" in metadata or len(metadata) > 0
    
    def test_save_results(self, output_dir):
        """Test saving results to file."""
        classification = ClassificationResult(
            document_type="CONTRACT",
            confidence=0.95,
            category="LEGAL"
        )
        
        metadata = DocumentMetadata(
            document_type="CONTRACT",
            title="Test Contract",
            classification=classification,
            text_length=1000,
            processing_time_seconds=0.5
        )
        
        result = save_results(metadata, output_dir)
        
        assert Path(result).exists()
        
        # Verify file content
        with open(result, 'r') as f:
            saved_data = json.load(f)
        
        assert saved_data["document_type"] == "CONTRACT"
        assert saved_data["title"] == "Test Contract"
    
    def test_process_document_direct_full_workflow(self, sample_pdf, output_dir):
        """Test the complete direct workflow."""
        result = process_document_direct(str(sample_pdf))
        
        assert isinstance(result, DocumentMetadata)
        assert result.document_type in ["CONTRACT", "INVOICE", "REPORT", "OTHER"]
        assert result.text_length > 0
        assert result.processing_time_seconds > 0
        assert len(result.classification.document_type) > 0


class TestDirectWorkflowModels:
    """Tests for Pydantic models in direct workflow."""
    
    def test_summary_result_model(self):
        """Test SummaryResult model validation."""
        result = SummaryResult(
            summary="This is a summary",
            character_count=1000,
            summary_length=50,
            reduction_ratio=0.05
        )
        
        assert result.summary == "This is a summary"
        assert result.reduction_ratio == 0.05
    
    def test_classification_result_model(self):
        """Test ClassificationResult model validation."""
        result = ClassificationResult(
            document_type="CONTRACT",
            confidence=0.95,
            category="LEGAL",
            subcategory="LICENSE"
        )
        
        assert result.document_type == "CONTRACT"
        assert result.confidence == 0.95
    
    def test_document_metadata_model(self):
        """Test DocumentMetadata model validation."""
        classification = ClassificationResult(
            document_type="CONTRACT",
            confidence=0.95,
            category="LEGAL"
        )
        
        metadata = DocumentMetadata(
            document_type="CONTRACT",
            classification=classification,
            text_length=5000,
            processing_time_seconds=1.23
        )
        
        assert metadata.document_type == "CONTRACT"
        assert metadata.text_length == 5000
        # Check serialization works
        json_str = metadata.model_dump_json()
        assert "CONTRACT" in json_str


class TestDirectWorkflowOrder:
    """Tests to verify direct workflow execution order."""
    
    def test_workflow_steps_executed_in_order(self, sample_pdf, monkeypatch):
        """Verify that all steps in direct workflow are executed."""
        execution_log = []
        
        # Monkey-patch functions to track execution
        original_extract = extract_text
        original_classify = classify_document
        original_extract_meta = extract_metadata
        
        def tracked_extract(pdf_bytes):
            execution_log.append("extract_text")
            return original_extract(pdf_bytes)
        
        def tracked_classify(text):
            execution_log.append("classify")
            return original_classify(text)
        
        def tracked_extract_meta(text, classification):
            execution_log.append("extract_metadata")
            return original_extract_meta(text, classification)
        
        monkeypatch.setattr(
            "direct_workflow.direct_example.extract_text",
            tracked_extract
        )
        monkeypatch.setattr(
            "direct_workflow.direct_example.classify_document",
            tracked_classify
        )
        monkeypatch.setattr(
            "direct_workflow.direct_example.extract_metadata",
            tracked_extract_meta
        )
        
        pdf_bytes = load_pdf(str(sample_pdf))
        text = extract_text(pdf_bytes)
        summarize_text(text)
        classification = classify_document(text)
        extract_metadata(text, classification)
        
        # Verify execution order
        assert "extract_text" in execution_log
        assert "classify" in execution_log
        assert "extract_metadata" in execution_log
        
        # All steps should execute regardless of content
        assert len(execution_log) == 3
