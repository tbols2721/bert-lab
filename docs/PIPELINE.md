# Build, tests and pipeline

This repository is source-only. There are no credentials, trained weights,
vocabularies, model downloads, private data, release binaries or hosted
inference dependencies in the pipeline.

## Local checks

From the repository root, using Python 3.11 or later and Node.js:

```sh
python3 .github/check_source.py
node --check app.js
bash -n run.sh
python3 -m unittest discover -s tests -v
```

The standard-library suite checks the real loopback CLI, static routes, headers,
JSON and mask validation, request limits, archive integrity and missing/duplicate
members, aggregate gzip inflation including tail, hidden extension headers,
sparse layouts, skipped members, corrupt gzip trailers and suppression of
uncaught-handler traceback logging. The optional tensor suite is skipped
explicitly when PyTorch, YAML or tokenizers are unavailable.

## CPU numerical verification

With the already authorized local Python tensor dependencies, the same
`unittest` command executes all four additional numerical tests on a tiny
generated checkpoint and invented vocabulary. It checks full forward masked-token
probability, attention against a direct mathematical reference, model limits and
duplicate archive rejection. The trained checkpoint is not needed.

The exact existing local ARM64 PyTorch image used for this candidate was
`nvcr.io/nvidia/pytorch:26.09-py3` (image ID
`sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6`).
The test container had no network, no GPU devices, read-only project mount,
temporary writable scratch only, and bounded CPU/memory. No image or model was
pulled. With that image already present locally, a comparable test invocation is:

```sh
docker run --rm --pull=never --runtime=runc --network=none --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=256m --cap-drop=ALL \
  --security-opt=no-new-privileges --pids-limit=256 --cpus=2 --memory=4g \
  --user "$(id -u):$(id -g)" -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  --mount "type=bind,src=$PWD,dst=/work,readonly" --workdir /work \
  --entrypoint python3 \
  sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6 \
  -m unittest discover -s tests -v
```

This is a repeatable test recipe for an existing authorized image, not an
instruction to pull the image, obtain a model, or use a GPU. Local real-mode
dependencies must be provided independently according to their licenses.

## GitHub Actions

The workflow `.github/workflows/ci.yml` runs on pull request, push to
`main`, or manual dispatch. It uses read-only repository contents permissions,
pins checkout by immutable commit, and disables persisted checkout
credentials. It has two jobs with five-minute deadlines:

- **Offline HTTP and optional CPU reference tests**: exact tracked source
  allowlist, bounded UTF-8 files, AST syntax and basic secret patterns; JavaScript
  syntax, shell syntax, then the entire offline suite. Hosted tensor tests can
  explicitly skip: hosted green is not evidence that the tensor path ran.
- **Full tracked-source Gitleaks scan**: fetches the specific v8.30.1 Linux x64
  release archive via HTTPS, checks the exact SHA-256 before extracting the
  scanner, then scans `git archive HEAD` with default rules and no ignore
  suppressions. The result is redacted; the scanner never prints matched secret
  values. This checks the exact source snapshot, not every possible secret
  type or all historical commits.

For matching local ARM64 verification, the official release checksum list
identifies `gitleaks_8.30.1_linux_arm64.tar.gz` with SHA-256
`e4a487ee7ccd7d3a7f7ec08657610aa3606637dab924210b3aee62570fb4b080`.
Verify before use. Source:
https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1.

Require both named jobs on the protected default branch. Do not use force
push or bypass its checks; review code before merging. There are no repository
secrets or write-scoped pipeline jobs needed. No automatic binary release,
Docker build, package publication, or deployment: these would be separate
explicitly reviewed workflows. Source checks and the scanner are not a complete
vulnerability audit, and a green run is not a guarantee that arbitrary supplied
models are safe.

## Scope of verified results

The final local host suite has 14 passing standard-library tests and four
explicit tensor skips. The isolated CPU-only test with the existing image has
18 passing tests, including the four real numerical tests on generated data.
The browser demo is synthetic; no trained checkpoint, real model vocabulary,
GPU inference or production deployment was tested.
