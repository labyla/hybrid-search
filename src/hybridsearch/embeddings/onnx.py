"""Local ONNX Runtime embeddings."""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path

DEFAULT_MODEL = "gpahal/bge-m3-onnx-int8"


class OnnxEmbedding:
    """ONNX Runtime embedding provider.

    Supports two ONNX model formats:
    - Models with ``dense_vecs`` or ``sentence_embedding`` output — used directly
    - Models with ``last_hidden_state`` output — CLS pooling + L2 normalize applied
    """

    _DEFAULT_BATCH_SIZE = 32

    def __init__(
        self,
        model_dir: str | Path | None,
        *,
        model_file: str = "model_quantized.onnx",
        model_id: str = DEFAULT_MODEL,
        batch_size: int = 0,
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
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self._tokenizer.enable_truncation(max_length=8192)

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
        self._model = model_id

        # Detect dimension from a probe embedding
        probe = self._encode(["hello"])
        self._dimension = len(probe[0])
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

        return await batched_embed(texts, self._embed_batch, self._batch_size)

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(self._encode, texts))

    def _encode(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        encoded = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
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
            # Fall back to CLS pooling on last_hidden_state
            idx = self._output_names.index("last_hidden_state")
            embeddings = outputs[idx][:, 0, :]

        # L2 normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / norms
        return normalized.tolist()
