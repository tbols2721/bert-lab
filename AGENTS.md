# Contributor instructions

- Preserve the manual BERT masked-token inference and clearly separate real model inference from the synthetic UI fixture. Do not claim real checkpoint, GPU, or benchmark verification when only the synthetic path ran.
- Never track model archives, vocabulary copies, private prompts, local paths, credentials or past device-specific results. Keep real weights outside the repository. Use only authorized local artifact inputs; do not download or start a model in CI.
- Do not run or change the user's existing local BERT server in development tests. Use temporary loopback ports and generated tiny vocab/checkpoints, CPU only, no network provider. Optional tensor tests must skip explicitly if dependencies are absent.
- Retain bounded aggregate gzip and raw tar header reading (no extraction), `weights_only=True`, model shape validation, local host/origin and body size checks, generic runtime errors, and no request or uncaught-handler traceback logging or external telemetry. Do not treat the server as an authenticated network service.
- Run `python3 -m unittest discover -s tests -v`, `node --check app.js`, and `python3 .github/check_source.py`. The separate checksum-pinned Gitleaks CI job scans complete committed source with default rules and no suppressions. Preserve pinned actions, read-only permissions and truthful test outcomes.
- Keep independent source/license citations and distinguish model artifact terms from the vocabulary's terms. Do not grant an upstream or project license on another party's behalf.
