#!/bin/bash
# render.sh [TAG]: teaser.pptx -> png/teaser[_TAG].png (2400 px wide) via LibreOffice
cd "$(dirname "$0")" && mkdir -p png && soffice --headless --convert-to pdf --outdir png teaser.pptx >/dev/null 2>&1 && pdftoppm -png -singlefile -scale-to-x 2400 -scale-to-y -1 png/teaser.pdf png/teaser${1:+_$1} && ls png
