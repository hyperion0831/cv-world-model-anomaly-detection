#!/bin/bash
# build_pdf.sh (2026-12-21): compile main.tex with tectonic in a temporary copy, so no aux files land here; -> main.pdf.
set -e; cd "$(dirname "$0")"; T=$(mktemp -d); cp -r main.tex refs.bib IEEEtran.cls figs "$T"/
(cd "$T" && "${TECTONIC:-$(command -v tectonic || echo /home/yiru/venvs/tex/bin/tectonic)}" -X compile main.tex > build.log 2>&1) || { tail -30 "$T/build.log"; exit 1; }
echo "overfull boxes: $(grep -c Overfull "$T/build.log" || true)"; grep -i "warning" "$T/build.log" | grep -v "Font shape" | head -8
cp "$T/main.pdf" main.pdf; rm -rf "$T"; echo "-> $(pwd)/main.pdf ($(pdfinfo main.pdf | awk '/Pages/{print $2}') pages)"
