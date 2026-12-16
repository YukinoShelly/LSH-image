"""Decoded query and provider contracts shared by fixtures and a future LSH backend."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from io import BytesIO
from typing import Literal, Protocol, Sequence, runtime_checkable
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
SUPPORTED_FORMATS = frozenset(("JPEG", "PNG", "WEBP"))


class QueryValidationError(ValueError):
    """An invalid request input; the HTTP adapter maps this to a 400 JSON body."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class QueryImage:
    """Original bytes plus fully decoded, EXIF-oriented RGB pixels.

    The bytes are retained for exact fixture identity; a re-encoded copy is a new
    query. Future feature extractors consume pixels, never the uploaded filename.
    Construct untrusted inputs with from_bytes before calling a SearchProvider.
    """

    raw_bytes: bytes = field(repr=False)
    pixels: Image.Image = field(repr=False, compare=False)
    format: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw_bytes).hexdigest()

    @property
    def width(self) -> int:
        return self.pixels.width

    @property
    def height(self) -> int:
        return self.pixels.height

    @classmethod
    def from_bytes(cls, raw: bytes) -> QueryImage:
        if not isinstance(raw, bytes) or not raw:
            raise QueryValidationError("invalid_image", "图片内容为空或无法读取。")
        if len(raw) > MAX_IMAGE_BYTES:
            raise QueryValidationError("image_too_large", "图片文件不能超过 10 MiB。")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(raw)) as image:
                    detected_format = image.format
                    if detected_format not in SUPPORTED_FORMATS:
                        raise QueryValidationError("unsupported_image_format", "请使用 PNG、JPEG 或 WebP 图片。")
                    if image.width * image.height > MAX_IMAGE_PIXELS:
                        raise QueryValidationError("image_too_many_pixels", "图片不能超过 2000 万像素。")
                    image.verify()
                # verify checks structure; a fresh open/load also catches truncated pixels.
                with Image.open(BytesIO(raw)) as image:
                    image.load()
                    pixels = ImageOps.exif_transpose(image).convert("RGB")
        except QueryValidationError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise QueryValidationError("image_too_many_pixels", "图片像素过多，无法处理。") from None
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
            raise QueryValidationError("invalid_image", "图片已损坏或不是有效图片。") from None
        return cls(raw_bytes=raw, pixels=pixels, format=detected_format)


@dataclass(frozen=True)
class RankedHit:
    rank: int
    image_id: str
    thumbnail_url: str
    cosine_score: float | None = None

    def to_dict(self) -> dict:
        return {"rank": self.rank, "image_id": self.image_id,
                "thumbnail_url": self.thumbnail_url, "cosine_score": self.cosine_score}


@dataclass(frozen=True)
class SignatureScan:
    count: int
    bits: int
    radius: int

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.count, self.bits, self.radius))
                or self.count < 0 or self.bits < 1 or not 0 <= self.radius <= self.bits):
            raise ValueError("invalid signature scan")


@dataclass(frozen=True)
class SearchOutcome:
    status: Literal["ready", "algorithm_pending"]
    source: Literal["fixture", "lsh", "none"]
    results: tuple[RankedHit, ...] = ()
    #: Handbook C-6: how many candidates the lookup produced before reranking.
    #: ``None`` means "this provider did not count" -- the fixture provider looks
    #: nothing up, so its response body keeps its four keys.
    candidate_count: int | None = None

    recall_at_100: float | None = None
    signature_scan: SignatureScan | None = None

    def __post_init__(self) -> None:
        if self.signature_scan is not None and (self.candidate_count is None
                or self.candidate_count > self.signature_scan.count):
            raise ValueError("inconsistent signature scan")
        if self.recall_at_100 is not None and (isinstance(self.recall_at_100, bool)
                or not isinstance(self.recall_at_100, (int, float)) or not 0 <= self.recall_at_100 <= 1):
            raise ValueError("recall_at_100 must be in [0, 1]")
        if self.candidate_count is not None:
            value = self.candidate_count
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("candidate_count must be a non-negative integer or None")

    def to_dict(self, request_id: str) -> dict:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        payload = {"request_id": request_id, "status": self.status, "source": self.source,
                   "results": [hit.to_dict() for hit in self.results]}
        if self.candidate_count is not None:
            payload["candidate_count"] = self.candidate_count
        if self.recall_at_100 is not None:
            payload["recall_at_100"] = self.recall_at_100
        if self.signature_scan is not None:
            payload["signature_scan"] = asdict(self.signature_scan)
        return payload


@runtime_checkable
class SearchProvider(Protocol):
    def search(self, query: QueryImage, k: int = 10) -> SearchOutcome:
        """Return at most k ordered hits; no matches is a successful empty result.

        Providers preserve rank order and use source='lsh' only for a real LSH
        implementation. Unsupported algorithms yield algorithm_pending/none.

        Handbook C-6 adds two optional extensions without changing this signature:
        a provider whose ``search`` also accepts ``probes=m`` (handbook 7.4
        multi-probe) declares ``probe_limit``, and any provider may report
        ``candidate_count`` on the returned outcome. Providers that declare
        neither behave exactly as before.
        """
        ...


@runtime_checkable
class MultiProbeSearchProvider(SearchProvider, Protocol):
    """Gallery index with request-scoped multi-probe support."""
    max_probes: int

    def search(self, query: QueryImage, k: int = 10, *, m: int = 0) -> SearchOutcome: ...


Vector = Sequence[float]


class SearchIndex(Protocol):
    """Opaque read-only algorithm index; its version identifies actual artifacts."""

    @property
    def version(self) -> str: ...


class FeatureExtractor(Protocol):
    def extract(self, image: QueryImage) -> Vector:
        """Return a nonempty finite feature vector; normalized for cosine reranking.

        Extraction failure raises an implementation error; [] is not a vector.
        This protocol does not load a model or implement feature extraction.
        """
        ...


class CandidateRetriever(Protocol):
    def candidates(self, vector: Vector, index: SearchIndex) -> Sequence[str]:
        """Return unique candidate image IDs, or [] for zero candidates.

        Candidate order has no ranking meaning; a missing/broken index is an
        error and must not be reported as a successful empty retrieval.
        """
        ...


class Reranker(Protocol):
    def rerank(self, vector: Vector, image_ids: Sequence[str], k: int) -> Sequence[RankedHit]:
        """Return at most k hits in final order with contiguous one-based ranks.

        [] candidates returns []; uncomputed cosine_score is None. Real scores
        are finite floats in [-1, 1]. Do not substitute zero for an unknown score.
        """
        ...
