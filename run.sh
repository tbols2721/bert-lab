#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
case "${1:-help}" in
  start) shift; exec python3 server.py "$@" ;;
  predict) shift; exec python3 bert.py "$@" ;;
  test) shift; exec python3 -m unittest discover -s tests -v "$@" ;;
  *) printf '%s\n' 'Usage: ./run.sh start --demo | start --checkpoint FILE --vocab FILE [--device cpu|cuda] | predict --checkpoint FILE --vocab FILE "Sentence [MASK]." | test' ;;
esac
