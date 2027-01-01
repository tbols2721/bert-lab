# Architecture and trust boundaries

BERT Lab is a small local learning application, not a model provider or public
inference service. It retains the original hand-written BERT encoder and
masked-token classifier. The browser UI and Python entrypoints are independent
of any account or hosted API.

## Components

| Component | Responsibility |
|---|---|
| `index.html`, `style.css`, `app.js` | Local editor, single mask, result scores and guide. Results are text nodes; no external assets or script injection. |
| `server.py` | HTTP on loopback by default, explicit fixture or model selection, strict local Host/Origin, bounded requests, one model operation at a time. |
| `archive_reader.py` | Standard-library gzip/tar reader for an explicitly supplied trusted local archive; no filesystem extraction. |
| `bert.py` | WordPiece tokenizer, tensor shape validation, manual encoder blocks, masked-position classification, softmax, top five. |
| `run.sh` | Thin entrypoint: start, predict, or test. |
| `tests/` | Synthetic HTTP, archive, and tensor regression fixtures; no trained weights. |

## Request and model data flow

1. The browser sends one sentence to the local HTTP endpoint. Request data is not persisted. Synthetic mode returns a deterministic five-score fixture and never imports tensor dependencies.
2. Actual model mode requires both a local NeMo-format checkpoint and matching local vocabulary. No model download is performed. Inputs stay outside Git and are explicitly selected by the operator.
3. The reader checks file type and compressed size, then streams gzip through a bounded reader into the streaming tar parser. Only the two exact expected regular member names are read as model bytes. Other bounded regular metadata and zero-size directories can be skipped; links, special members and sparse layouts are rejected.
4. The configuration is read with safe YAML parsing. The weights are deserialized with PyTorch `weights_only=True`, not as arbitrary Python objects. Model dimensions, required tensor names, shapes and types are checked before use.
5. WordPiece encoding inserts the boundary tokens. The embeddings for token, position and token type are summed and normalized. Each encoder block computes bidirectional scaled dot-product attention, dense projection, residual normalization, GELU feed-forward, and another residual normalization.
6. The vector at the masked position passes through the classifier. Softmax runs over the vocabulary before selecting the top five. The UI displays the returned scores and labels fixture results as synthetic.

## Archive and HTTP limits

- Configuration: up to 64 KiB. Weights: up to 1 GiB.
- Aggregate compressed file size and actual inflated bytes: up to 1 GiB plus
  32 MiB. Inflated accounting includes padding, skipped data, metadata, and the
  gzip tail; even after tar end-of-archive the gzip stream is checked to EOF.
- Every raw header (including internal PAX/GNU extension headers) is counted
  toward 64 headers. Individual extension bodies are limited to 64 KiB before
  tarfile's internal parser reads them. Sparse archives are rejected. Unknown
  regular members are limited to 16 MiB each. Known model members have their
  stricter limits. The implementation uses a tested `TarInfo` extension hook;
  rerun the pure-standard-library archive test suite when changing Python.
- HTTP request body: at most 32 KiB, 4,096 sentence characters, exactly one mask,
  up to the configured 512-position maximum. Eight concurrent connection slots
  and ten-second socket timeout; model execution is serialized.
- Host and Origin must match the loopback server address. Requests and uncaught
  handler exceptions are not logged; the normal threaded-server traceback and
  client-address logging are suppressed. Local errors return bounded, generic
  messages and ordinary input validation feedback.
- Real model weights must be trusted. The reader, shape checks and
  `weights_only=True` are defense in depth, not a safe execution sandbox for
  hostile archives or arbitrary checkpoints.

Do not expose this server to a network. The explicit container bind option
requires a separate host loopback-only port publication. No authentication,
multi-tenant security, remote deployment or operational GPU benchmark is
implemented. Browser results are not evidence of factual correctness.
