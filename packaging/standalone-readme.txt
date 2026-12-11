HybridSearch for macOS 15 ARM64

Verify the archive SHA-256 against the release's SHA256SUMS before extracting.
Run ./hybridsearch --version from this directory. The launcher can also be
called by absolute path or through a symlink.

Extract the separately versioned BGE-M3 INT8 model. Set HYBRIDSEARCH_MODEL_DIR
to the model/ directory inside that archive and run:

  ./hybridsearch --project ~/notes index
  ./hybridsearch --project ~/notes search "connection timeout" --mode hybrid

Keyword searches against an existing index also work without model files:

  ./hybridsearch --project ~/notes search "statement_timeout" --mode bm25

This distribution uses ad-hoc signatures for macOS ARM64. It has no Developer
ID signature or Apple notarization. Gatekeeper can block downloaded copies.
Follow Apple's Open Anyway instructions only after checking the source and hash.
See the project's docs/distribution.md for details and the wheel alternative.

See LICENSE and THIRD_PARTY_NOTICES.md for license information.
