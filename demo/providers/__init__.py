"""Replace FixtureSearchProvider with a SearchProvider implementation at registration."""
from .fixture import FixtureSearchProvider, ImageCatalog
from .interfaces import (
    CandidateRetriever, FeatureExtractor, MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS,
    MultiProbeSearchProvider, QueryImage, QueryValidationError, RankedHit, Reranker, SearchIndex,
    SearchOutcome, SearchProvider, SUPPORTED_FORMATS, Vector,
)

__all__ = [
    "FixtureSearchProvider", "ImageCatalog", "QueryImage", "QueryValidationError", "RankedHit",
    "SearchOutcome", "SearchProvider", "FeatureExtractor", "CandidateRetriever",
    "Reranker", "SearchIndex", "Vector", "MAX_IMAGE_BYTES", "MAX_IMAGE_PIXELS",
    "SUPPORTED_FORMATS", "MultiProbeSearchProvider",
]
