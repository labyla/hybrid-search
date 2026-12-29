"""Local ONNX Runtime embeddings."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path

DEFAULT_MODEL = "gpahal/bge-m3-onnx-int8"


PROFILES = {
    "bge-m3": DEFAULT_MODEL,
    "jina-code": "jinaai/jina-embeddings-v2-base-code",
    "e5-small": "Xenova/multilingual-e5-small",
}


def _token_batches(encodings, limit):
    """Bound padded input tokens. A long individual input runs alone."""
    batch = []
    longest = 0
    for encoding in encodings:
        length = len(encoding.ids)
        if batch and max(longest, length) * (len(batch) + 1) > limit:
            yield batch
            batch = []
            longest = 0
        batch.append(encoding)
        longest = max(longest, length)
    if batch:
        yield batch


class OnnxEmbedding:
    """ONNX Runtime embedding provider.

    Supports two ONNX model formats:
    - Models with ``dense_vecs`` or ``sentence_embedding`` output — used directly
    - Models with ``last_hidden_state`` output — CLS or masked mean by profile
    """

    _DEFAULT_BATCH_SIZE = 32
    _token_budget = 1536
    _profile = "bge-m3"

    def __init__(
        self,
        model_dir: str | Path | None,
        *,
        model_file: str = "model_quantized.onnx",
        model_id: str | None = None,
        batch_size: int = 0,
        profile: str = "bge-m3",
        token_budget: int = 1536,
    ) -> None:
        if model_dir is None:
            raise ValueError("Set embedding.model_dir or HYBRIDSEARCH_MODEL_DIR to the local ONNX model directory.")
        directory = Path(model_dir).expanduser().resolve()
        tok_path = directory / "tokenizer.json"
        if Path(model_file).name != model_file or model_file in {"", ".", ".."}:
            raise ValueError("embedding.model_file must be an ONNX filename inside embedding.model_dir.")
        model_path = directory / model_file
        for path in (tok_path, model_path):
            if not path.is_file():
                raise FileNotFoundError(f"Local embedding asset is missing: {path}")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        self._tokenizer = Tokenizer.from_file(str(tok_path))
        if profile not in PROFILES or token_budget < 1:
            raise ValueError("Invalid embedding profile or token budget.")
        self._profile = profile
        self._token_budget = token_budget
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(max_length=512 if profile == "e5-small" else 8192)

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._output_names = [o.name for o in self._session.get_outputs()]
        self._dense_output = next(
            (name for name in ("dense_vecs", "sentence_embedding") if name in self._output_names),
            None,
        )
        if self._dense_output is None and "last_hidden_state" not in self._output_names:
            raise RuntimeError(f"No supported embedding output in {model_path}: {self._output_names}")
        # BERT-family exports (e.g. Xenova/all-MiniLM-L6-v2) declare a
        # token_type_ids input; XLM-R-family exports (e.g. bge-m3) do not.
        # Session.run() requires every declared input to be fed.
        input_names = {i.name for i in self._session.get_inputs()}
        self._needs_token_type_ids = "token_type_ids" in input_names
        self._model = model_id or PROFILES[profile]

        # Detect dimension from a probe embedding
        probe = self._encode(["hello"])
        self._dimension = len(probe[0])
        expected = {"jina-code": 768, "e5-small": 384}.get(profile)
        if expected is not None and self._dimension != expected:
            raise ValueError(f"{profile} expects {expected} dimensions, got {self._dimension}. Check model_dir.")
        self._batch_size = batch_size if batch_size > 0 else self._DEFAULT_BATCH_SIZE

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def batch_size(self) -> int:
        return self._batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        from .utils import batched_embed

        if self._profile == "e5-small":
            texts = ["passage: " + text for text in texts]
        return await batched_embed(texts, self._embed_batch, self._batch_size)

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_queries([query]))[0]

    async def embed_queries(self, queries: list[str]) -> list[list[float]]:
        from .utils import batched_embed

        prefix = "query: " if self._profile == "e5-small" else ""
        return await batched_embed([prefix + q for q in queries], self._embed_batch, self._batch_size)

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(self._encode, texts))

    def _encode(self, texts: list[str]) -> list[list[float]]:
        encoded = self._tokenizer.encode_batch(texts)
        return [v for batch in _token_batches(encoded, self._token_budget) for v in self._infer(batch)]

    def _infer(self, encoded):
        import numpy as np

        width = max(len(e.ids) for e in encoded)
        input_ids = np.full((len(encoded), width), 1, dtype=np.int64)
        attention_mask = np.zeros_like(input_ids)
        for row, e in enumerate(encoded):
            input_ids[row, : len(e.ids)] = e.ids
            attention_mask[row, : len(e.ids)] = e.attention_mask
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._needs_token_type_ids:
            # Single-sequence embedding: segment ids are all zero.
            feed["token_type_ids"] = np.zeros_like(input_ids)
        outputs = self._session.run(None, feed)

        if self._dense_output is not None:
            idx = self._output_names.index(self._dense_output)
            embeddings = outputs[idx]
        else:
            hidden = outputs[self._output_names.index("last_hidden_state")]
            if self._profile in ("jina-code", "e5-small"):
                mask = attention_mask[:, :, None].astype(np.float32)
                embeddings = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
            else:
                embeddings = hidden[:, 0, :]

        # L2 normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Invalid embedding norm.")
        normalized = embeddings / norms
        return normalized.tolist()
