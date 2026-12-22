#!/bin/bash
# render.sh NAME...: out/NAME.pptx -> ../figs/NAME.pdf (vector, text stays text, images lossless) and out/NAME.png (300 px per printed inch x2 for looking)
cd "$(dirname "$0")"; O='pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}'
f=(); for n in "$@"; do f+=("out/$n.pptx"); done
soffice -env:UserInstallation=file:///tmp/claude-1000/lo_figs --headless --convert-to "$O" --outdir ../figs "${f[@]}" >/dev/null 2>&1
for n in "$@"; do pdftoppm -png -singlefile -r 150 ../figs/$n.pdf out/$n & done; wait; ls -la "${@/#/../figs/}" 2>/dev/null; for n in "$@"; do pdfinfo ../figs/$n.pdf | grep "Page size"; done
