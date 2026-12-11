# Supplemental license sources

The build copies wheel notices from the exact installed distributions. The files
in this directory supplement upstream wheels that lack a notice or contain
native dependencies that have no separate wheel metadata.

| Local file | Source license |
|---|---|
| `milvus-lite.txt` | [Milvus Lite 2.5.1](https://github.com/milvus-io/milvus-lite/blob/v2.5.1/LICENSE) |
| `knowhere.txt` | [Knowhere](https://github.com/zilliztech/knowhere/blob/v2.6.1/LICENSE) |
| `gflags.txt` | [gflags 2.2.2](https://github.com/gflags/gflags/blob/v2.2.2/COPYING.txt) |
| `glog.txt` | [glog 0.6.0](https://github.com/google/glog/blob/v0.6.0/COPYING) |
| `double-conversion.txt` | [double-conversion](https://github.com/google/double-conversion/blob/v3.3.0/COPYING) |
| `onetbb.txt` | [oneTBB](https://github.com/oneapi-src/oneTBB/blob/v2021.9.0/LICENSE.txt) |
| `openmp.txt` | [LLVM OpenMP](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/openmp/LICENSE.TXT) |
| `tokenizers.txt` | [Tokenizers 0.22.2](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE) |
| `flatbuffers.txt` | [FlatBuffers 25.12.19](https://github.com/google/flatbuffers/blob/v25.12.19/LICENSE) |
| `tqdm.txt` | [tqdm 4.67.3](https://github.com/tqdm/tqdm/blob/v4.67.3/LICENCE) |
| `bge-m3.txt` | [FlagEmbedding MIT text](https://github.com/FlagOpen/FlagEmbedding/blob/v1.3.5/LICENSE). The base model and quantized export are attributed separately in the model archive. |

Milvus Lite's native libraries are copied from its pinned wheel. The table
identifies license-text sources. Versions in these links do not substitute for
the native files' hashes in the release SBOM.
