# HybridSearch 0.1.2 release report

The local release was built on Apple Silicon with macOS 15.6.1 and CPython
3.13.13. The checks compare the source tree to its pre-change hashes and the
results to MemSearch `9cc2d70ad467692cc32102b240724ada4e969969`.

## Repository layout

```text
.github/workflows/  CI, application release and model release
src/hybridsearch/    CLI and search engine
tests/              unit and integration suite
evaluation/         pinned baseline, corpora and benchmark results
docs/               architecture, reference, setup and distribution
packaging/          pinned inputs, allowlist, builders, verification and notices
dist/               ignored local build artifacts
```

Repository cleanup removed obsolete upstream configuration and empty plugin
directories. Ruff, pytest-cov, the tests, baseline and benchmarks remain in
the repository. The English README and architecture guide use five Mermaid
diagrams. [Architecture](architecture.md) · [Changelog](../CHANGELOG.md)

## Artifacts

Unpacked sizes are the sum of regular file bytes, before filesystem block
allocation and archive padding.

| Artifact | Archive bytes | Unpacked bytes | Contents |
|---|---:|---:|---|
| `hybridsearch-0.1.2-py3-none-any.whl` | 32,866 | 94,695 | Python package, entry point, metadata and MIT license |
| `hybridsearch-0.1.2-macos-arm64.tar.gz` | 79,358,618 | 279,873,313 | Launcher, CPython, search package and pinned runtime, native libraries, notices, file manifest and quick start |
| `bge-m3-int8-2b34e84df040034d4b9eabb62383a87c18955822.tar.gz` | 409,198,764 | 587,043,080 | ONNX weights, tokenizer, revision and hash manifest, MIT license and attribution |

Application artifacts, release notes, SBOMs and checksums are in
`dist/0.1.2/`. The model archive and its own checksum file are in
`dist/model-bge-m3-int8-2b34e84df040034d4b9eabb62383a87c18955822/`.
The application archive contains neither model weights nor development
tools, tests, benchmarks or caches.

## Validation

- Installed wheel in a new virtual environment from the locked dependency
  set. All 150 tests passed with 93% coverage, including the real ONNX model.
- Local CI and application release checks used an IP-denial sandbox. Wheel
  and standalone comparisons matched 16 chunks and 96 rankings at k=5
  and k=10 across dense, BM25 and hybrid.
- The standalone smoke test used a relocated path containing spaces, denied
  reads from Homebrew and the external runtime, compared batch and individual
  results in all modes, exercised BM25 with an absent model path and checked
  that the native child exited and its socket disappeared.
- The native manifest covers 84 ARM64 Mach-O files. Verification resolves
  relative loader paths within the archive and permits absolute loads only
  from macOS system library locations. Every native file passed signature
  verification after relocation.
- The independent model dry run validated the archive and ran the smoke test
  using its extracted model. The outer manifest and notices leave the input
  to the existing model digest unchanged. CI obtains its frozen reference
  assets from the baseline record independently of the model release manifest.
  A combined smoke test used both final archives and invoked the standalone
  launcher through a symlink.
- Both SBOMs passed the CycloneDX 1.6 schema check. Checksums, inventories and
  licenses passed validation. The verifier rejected an unexpected release file,
  a wrong tag and a corrupted model input.
- Ruff, formatting, Mermaid parsing and actionlint passed. The three
  workflows were validated through their local commands. GitHub-hosted
  execution and publication remain pending authorization.

## Downloaded archive and Gatekeeper

The final standalone archive was downloaded over loopback HTTP, checked against
its release hash, and marked with a simulated browser quarantine attribute.
macOS tar propagated the attribute to the embedded interpreter. Gatekeeper
assessments were enabled, and `spctl --assess --type execute` rejected the
quarantined interpreter with exit code 3. The quarantined launch did not
complete within 10 seconds. The ordinary extracted copy passed the offline
runtime checks. This build uses ad-hoc signatures and has no Apple notarization.

[Release procedure and offline installation](distribution.md)
