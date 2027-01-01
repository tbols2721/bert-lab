# BERT Lab

A local interactive masked-language-model learning tool. Replace one word with `[MASK]`, predict the top five tokens and compare how the ranking changes with the surrounding text. The web interface, direct Python inference and tests are included. **No checkpoint, vocabulary, personal model settings, past hardware results or credentials are distributed.**

## Try the interface without a model

Python 3.11+ is sufficient for the explicit synthetic UI demonstration:

```sh
./run.sh start --demo
```

Open `http://127.0.0.1:8765/` in the browser. The page displays **Synthetic demo** and five deterministic fixture scores. They are not BERT predictions or learned language probabilities. This mode tests the interface and request path without any tensor dependencies, network provider, vocabulary, or weights. Ctrl/Command+Enter invokes Predict. Stop with Ctrl+C.

## Actual BERT inference (opt-in)

This implementation targets [NVIDIA NGC BERT Base Uncased 1.0.0rc1](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/bertbaseuncased/1.0.0rc1), using a manual PyTorch encoder and WordPiece tokenizer. Obtain an authorized local copy of that checkpoint and its matching vocabulary independently. The [Google BERT Base Uncased vocabulary](https://huggingface.co/google-bert/bert-base-uncased/blob/main/vocab.txt) is listed in a repository with [Apache-2.0 terms](https://huggingface.co/google-bert/bert-base-uncased/blob/main/LICENSE); the local lab's historical vocabulary file is deliberately omitted because its exact byte provenance has not been established. Record the exact source revision, checksum and license of any file you obtain, and verify its suitability. The NGC model is governed by the NGC terms or its applicable license, as described by the official NGC model card; do not treat the vocabulary's license as the checkpoint's license. The lab does not download or load a second model.

Use a trusted Python environment with PyTorch, PyYAML and Hugging Face Tokenizers. Model loading requires a PyTorch version supporting `weights_only=True` and `scaled_dot_product_attention`; use a maintained and reviewed release. Optional dependencies and environment setup are independent of this source repository. The CPU synthetic test used an existing local PyTorch image, `nvcr.io/nvidia/pytorch:26.09-py3` with local image ID `sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6` (ARM64). This is not a required image or an automatic download.

```sh
./run.sh start --checkpoint /path/to/bertbaseuncased.nemo --vocab /path/to/vocab.txt --device cpu
./run.sh predict --checkpoint /path/to/bertbaseuncased.nemo --vocab /path/to/vocab.txt --device cpu 'The cat sat on the [MASK].'
```

Use `--device cuda` only if you intend to run actual inference on a supported local GPU; default is CPU. The trained checkpoint and real GPU were **not retested** for this public edition. The actual BERT path was exercised with a tiny generated synthetic archive on CPU. A model file must be trusted; `weights_only=True`, shape checks and bounded archive reading are defense in depth, not a guarantee of safety for arbitrary archives.

The server binds to loopback by default and rejects unexpected host/origin headers. `--container-bind` binds inside an isolated container only, for a separate deployment with a host loopback-only port mapping; never publish it to a network or run it on an untrusted host. It is a local teaching tool, not a production authenticated service. No request bodies are logged by the service. The browser sends prompts to the local process. No telemetry, persistence or remote inference API is included.

## Learning experiment

Try both sentences and make a prediction before you click Predict:

```text
He picked up the [MASK] and answered the call.
He picked up the [MASK] and started reading.
```

BERT considers text before and after the blank. A token probability is a model score over the full vocabulary, not a fact check. Top five scores need not sum to one. WordPiece tokens can include punctuation and subword pieces, including `##` continuations. The trained model's published context limit is 512 tokens including boundaries.

To follow the computation:

1. `app.js` sends one sentence to the local `server.py` request handler. The frontend uses text nodes for results, not injected HTML.
2. `bert.py` reads the two expected configuration and tensor members into memory without extracting archive files. It validates the configured dimensions and required tensors and uses the supplied matching vocabulary.
3. WordPiece tokenization adds boundary tokens. The model sums word, position and token-type embeddings; it applies bidirectional attention and the feed-forward transformations, residuals and normalization.
4. The masked position passes through the classifier. Softmax operates over all output tokens before selecting five. This is an educational reference for this model's tensor naming, not arbitrary BERT checkpoint compatibility.

See [Devlin et al., BERT](https://arxiv.org/abs/1810.04805), the [original Google BERT repository](https://github.com/google-research/bert), and the NGC model card for the underlying architecture.

## Tests and limits

```sh
./run.sh test
node --check app.js
python3 .github/check_source.py
```

The standard library suite starts the actual local demo CLI with a temporary port and tests static routes, security headers, request size/format, correct and incorrect Host/Origin, and fixture scoring. It also verifies total gzip inflation, bounded internal tar extension headers, sparse-member rejection, skipped members, corrupt trailers, and absence of uncaught-handler traceback or client-address logging. The optional tensor suite creates a tiny random-weight checkpoint and an invented vocabulary in a temporary directory. It tests actual CPU forward probabilities against a known softmax, scaled attention against an explicit mathematical reference, mask/position limits and duplicate archive members. It reports **skips**, not passing model tests, if tensor dependencies are missing. A source integrity job and checksum-pinned default-rule Gitleaks scan cover the entire committed snapshot; no source suppressions are used. CI does not pull a model image or weights.

Locally the host standard library suite completed 14 tests with four tensor tests explicitly skipped; the existing pinned ARM64 PyTorch container completed all 18 using CPU, no GPU device or network, read-only source and a generated checkpoint. Headless Chromium also rendered the actual local synthetic UI with five displayed scores and its demo warning. The original trained weights, GPU throughput, real production deployment and outside-network access were not tested or claimed.

See [architecture and trust boundaries](docs/ARCHITECTURE.md) and [build, tests, and pipeline](docs/PIPELINE.md) for implementation details, source scanning, and the CPU-only verification recipe.

The original lab implementation was retained as first-party source and cleaned for a source-only public candidate. No upstream model or vocabulary files are included; check upstream terms independently. No repository-wide license grant is implied by this candidate.
