#!/bin/bash
# build_pdf.sh (2026-12-18): compile main.tex locally with tectonic (tectonic on PATH, or $TECTONIC; on the workstation the conda env ~/venvs/tex).
# Builds in a temporary copy so no aux files land here; -> main.pdf next to main.tex. Overleaf stays the reference build.
set -e; cd "$(dirname "$0")"; T=$(mktemp -d); cp -r main.tex refs.bib figs "$T"/
(cd "$T" && "${TECTONIC:-$(command -v tectonic || echo /home/yiru/venvs/tex/bin/tectonic)}" -X compile main.tex > build.log 2>&1) || { tail -30 "$T/build.log"; exit 1; }
echo "overfull boxes: $(grep -c Overfull "$T/build.log" || true)"; cp "$T/main.pdf" main.pdf; rm -rf "$T"; echo "-> $(pwd)/main.pdf"
