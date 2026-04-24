"""
Domain-specific exceptions for the RAG Knowledge Base.
"""


class KnowledgeBaseError(Exception):
    """Base exception for all application errors."""


class DocumentNotFoundError(KnowledgeBaseError):
    def __init__(self, document_id: str):
        self.document_id = document_id
        super().__init__(f"Document '{document_id}' not found")


class DocumentProcessingError(KnowledgeBaseError):
    def __init__(self, filename: str, reason: str):
        self.filename = filename
        self.reason = reason
        super().__init__(f"Failed to process '{filename}': {reason}")


class UnsupportedFileTypeError(KnowledgeBaseError):
    def __init__(self, extension: str, allowed: list[str]):
        self.extension = extension
        self.allowed = allowed
        super().__init__(
            f"File type '.{extension}' is not supported. Allowed: {', '.join(allowed)}"
        )


class FileTooLargeError(KnowledgeBaseError):
    def __init__(self, filename: str, size_mb: float, max_mb: int):
        super().__init__(
            f"File '{filename}' ({size_mb:.1f} MB) exceeds the {max_mb} MB limit"
        )


class EmbeddingError(KnowledgeBaseError):
    def __init__(self, reason: str):
        super().__init__(f"Embedding generation failed: {reason}")


class LLMError(KnowledgeBaseError):
    def __init__(self, provider: str, reason: str):
        self.provider = provider
        super().__init__(f"LLM error ({provider}): {reason}")


class SearchError(KnowledgeBaseError):
    def __init__(self, reason: str):
        super().__init__(f"Search failed: {reason}")


class CollectionNotFoundError(KnowledgeBaseError):
    def __init__(self, collection_id: str):
        self.collection_id = collection_id
        super().__init__(f"Collection '{collection_id}' not found")
