"""
Vector Similarity Search Backend Service
=======================================

This backend service is designed to store, manage, and query
high-dimensional vectors using similarity search techniques.

Key Design Principles:
- Clean separation of concerns
- Scalable service-oriented architecture
- Extensible similarity engine
- Persistent storage abstraction
- Production-style API structure

NOTE:
This is a demonstration-oriented implementation for portfolio
and educational purposes. Heavy infrastructure dependencies
are intentionally abstracted.
"""

# ============================================================
# Standard Library Imports
# ============================================================

import uuid
import math
import time
import logging
from typing import List, Dict, Any, Optional

# ============================================================
# Third-Party Imports
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ============================================================
# Logging Configuration
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration Layer
# ============================================================

class AppConfig:
    """
    Centralized application configuration.
    """

    SERVICE_NAME = "Vector Similarity Search Backend"
    VERSION = "1.0.0"
    DEFAULT_TOP_K = 5
    MAX_VECTOR_SIZE = 2048


config = AppConfig()

# ============================================================
# Data Models (API Contracts)
# ============================================================

class VectorMetadata(BaseModel):
    source: Optional[str] = None
    description: Optional[str] = None


class VectorCreateRequest(BaseModel):
    vector: List[float] = Field(..., description="High-dimensional vector")
    metadata: Optional[VectorMetadata] = None


class VectorCreateResponse(BaseModel):
    vector_id: str
    status: str


class SimilaritySearchRequest(BaseModel):
    query_vector: List[float]
    top_k: int = Field(default=config.DEFAULT_TOP_K)


class SimilarityResult(BaseModel):
    vector_id: str
    distance: float
    metadata: Dict[str, Any]


class SimilaritySearchResponse(BaseModel):
    results: List[SimilarityResult]
    total_vectors: int


# ============================================================
# Persistence Layer (Repository Pattern)
# ============================================================

class VectorRepository:
    """
    Repository abstraction for vector persistence.

    In production, this could be backed by:
    - PostgreSQL + pgvector
    - FAISS index
    - Milvus / Pinecone
    """

    def __init__(self):
        self._storage: Dict[str, Dict[str, Any]] = {}

    def insert(self, vector: List[float], metadata: Dict[str, Any]) -> str:
        vector_id = str(uuid.uuid4())
        self._storage[vector_id] = {
            "vector": vector,
            "metadata": metadata,
            "created_at": time.time(),
        }
        logger.info(f"Vector stored with ID={vector_id}")
        return vector_id

    def fetch_all(self) -> Dict[str, Dict[str, Any]]:
        return self._storage

    def count(self) -> int:
        return len(self._storage)


# ============================================================
# Similarity Engine
# ============================================================

class DistanceMetrics:
    """
    Collection of distance metric implementations.
    """

    @staticmethod
    def euclidean(v1: List[float], v2: List[float]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    @staticmethod
    def cosine(v1: List[float], v2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1))
        norm2 = math.sqrt(sum(b * b for b in v2))
        if norm1 == 0 or norm2 == 0:
            return 1.0
        return 1 - (dot / (norm1 * norm2))


class SimilarityEngine:
    """
    Handles similarity computation and ranking.
    """

    def __init__(self, metric: str = "euclidean"):
        self.metric = metric

    def compute_distance(self, v1: List[float], v2: List[float]) -> float:
        if self.metric == "cosine":
            return DistanceMetrics.cosine(v1, v2)
        return DistanceMetrics.euclidean(v1, v2)

    def search(
        self,
        query_vector: List[float],
        vectors: Dict[str, Dict[str, Any]],
        top_k: int,
    ) -> List[SimilarityResult]:
        scored_results = []

        for vector_id, record in vectors.items():
            distance = self.compute_distance(query_vector, record["vector"])
            scored_results.append(
                SimilarityResult(
                    vector_id=vector_id,
                    distance=distance,
                    metadata=record["metadata"],
                )
            )

        scored_results.sort(key=lambda x: x.distance)
        return scored_results[:top_k]


# ============================================================
# Service Layer (Business Logic)
# ============================================================

class VectorSearchService:
    """
    Core application service orchestrating repository
    and similarity engine.
    """

    def __init__(self):
        self.repository = VectorRepository()
        self.engine = SimilarityEngine(metric="euclidean")

    def validate_vector(self, vector: List[float]):
        if len(vector) == 0:
            raise HTTPException(status_code=400, detail="Vector cannot be empty")
        if len(vector) > config.MAX_VECTOR_SIZE:
            raise HTTPException(status_code=400, detail="Vector size exceeds limit")

    def add_vector(self, request: VectorCreateRequest) -> VectorCreateResponse:
        self.validate_vector(request.vector)
        metadata = request.metadata.dict() if request.metadata else {}
        vector_id = self.repository.insert(request.vector, metadata)
        return VectorCreateResponse(vector_id=vector_id, status="stored")

    def search(self, request: SimilaritySearchRequest) -> SimilaritySearchResponse:
        self.validate_vector(request.query_vector)
        vectors = self.repository.fetch_all()
        results = self.engine.search(
            query_vector=request.query_vector,
            vectors=vectors,
            top_k=request.top_k,
        )
        return SimilaritySearchResponse(
            results=results,
            total_vectors=self.repository.count(),
        )


# ============================================================
# API Layer
# ============================================================

app = FastAPI(
    title=config.SERVICE_NAME,
    version=config.VERSION,
    description="Backend service for vector similarity search",
)

service = VectorSearchService()


@app.post("/vectors", response_model=VectorCreateResponse)
def create_vector(request: VectorCreateRequest):
    """
    Store a high-dimensional vector with optional metadata.
    """
    return service.add_vector(request)


@app.post("/search", response_model=SimilaritySearchResponse)
def similarity_search(request: SimilaritySearchRequest):
    """
    Perform similarity search using distance-based matching.
    """
    return service.search(request)


@app.get("/stats")
def stats():
    """
    Returns basic service statistics.
    """
    return {
        "service": config.SERVICE_NAME,
        "version": config.VERSION,
        "stored_vectors": service.repository.count(),
    }


@app.get("/health")
def health():
    """
    Health check endpoint.
    """
    return {"status": "healthy"}
