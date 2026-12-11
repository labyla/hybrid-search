"""Built-in embedding provider."""

from .onnx import DEFAULT_MODEL, OnnxEmbedding

__all__ = ["DEFAULT_MODEL", "OnnxEmbedding"]
