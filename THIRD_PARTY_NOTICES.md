# Third-party notices

HybridSearch includes code from MemSearch, copyright (c) 2025 Zilliz Inc., under MIT. The original license is in `LICENSE`. [MemSearch source](https://github.com/zilliztech/memsearch/tree/9cc2d70ad467692cc32102b240724ada4e969969)

## Docker runtime

The image contains Debian Bookworm Slim, CPython 3.13, the locked HybridSearch
runtime wheels and shared libraries. The SPDX SBOM is attached to each
platform image. Debian's base notices are under `/usr/share/doc/`. The
application, CPython, wheel and additional native notices are collected under
`/usr/share/licenses/hybridsearch/`. The `copied-debian-libraries.json` there
records the Debian packages and exact versions for libraries copied from the
pinned Python base image. Debian packages and corresponding sources can be
looked up using that inventory. [Debian packages](https://packages.debian.org/bookworm/) · [Debian source archives](https://sources.debian.org/)

Milvus Lite includes a compiled binary and third-party libraries in its wheels.
The supplemental Linux notices cover OpenBLAS, GNU runtime libraries and
zlib alongside the Milvus Lite native notices.
[Milvus Lite 2.5.1 source](https://github.com/milvus-io/milvus-lite/tree/v2.5.1)

## Historical macOS standalone archive (0.1.2)

[Historical release report](docs/release-0.1.2.md)

The archive contains versioned Python distributions listed in its CycloneDX SBOM. License files from the installed wheels are preserved in the packages and indexed under `licenses/wheels/`. The CPython license and notices from the Python Build Standalone distribution are under `licenses/cpython/`. [CPython distribution and source](https://github.com/astral-sh/python-build-standalone/releases/tag/20260408)

The Milvus Lite wheel includes a native executable and shared libraries. Supplemental license texts in `licenses/native/` cover Knowhere, double-conversion, gflags, glog, oneTBB and LLVM OpenMP. The bundled copy has relocatable native loader paths and ad-hoc signatures. [Milvus Lite 2.5.1 source](https://github.com/milvus-io/milvus-lite/tree/v2.5.1)

ONNX Runtime ships its MIT license and a separate third-party notice in the runtime package. Supplemental wheel notices are in `licenses/wheels/` for distributions whose metadata omits the text. Source repositories for these notices and native components are recorded in [the packaging notice index](packaging/notices/README.md).

## Model archive

BGE-M3 INT8 is an ONNX quantization by gpahal of the BAAI BGE-M3 model. Both model cards identify MIT as the license. The separate archive contains its exact source revision, file hashes, attribution and MIT notice. [BAAI BGE-M3](https://huggingface.co/BAAI/bge-m3) · [Pinned quantized model card](https://huggingface.co/gpahal/bge-m3-onnx-int8/blob/2b34e84df040034d4b9eabb62383a87c18955822/README.md)

## Tree-sitter grammars

The source build uses the Tree-sitter Python binding and the C, C++, C#, Go, Java, JavaScript, Kotlin, PHP, Rust and TypeScript grammar distributions. See `pyproject.toml` and `uv.lock` for exact releases and file hashes. Each package ships its own license. The image staging step copies license files from wheel metadata into the runtime notices directory.
