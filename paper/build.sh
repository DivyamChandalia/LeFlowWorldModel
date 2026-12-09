#!/bin/bash
# Build a paper PDF with Tectonic (a self-contained TeX engine that fetches the TeX packages it needs on first use and
# runs BibTeX itself). Installs Tectonic into home/texenv with conda (conda-forge) the first time.
# paper/main.pdf is always the latest manuscript: a build of paper/main.tex is also copied there.
# usage, from the repository root: bash paper/build.sh [TEXFILE=paper/main.tex] [OUTPUT=paper/revision2.pdf]
set -euo pipefail
cd "$(dirname "$0")/.."
TEX=${1:-paper/main.tex}
OUT=${2:-paper/revision2.pdf}
ENV=home/texenv
if [ ! -x "$ENV/bin/tectonic" ]; then
  conda create -y -q -p "$ENV" -c conda-forge --override-channels tectonic
fi
BUILD=$(mktemp -d)
"$ENV/bin/tectonic" --keep-logs --outdir "$BUILD" "$TEX"
cp "$BUILD/$(basename "${TEX%.tex}").pdf" "$OUT"
grep -i "warning.*undefined\|overfull" "$BUILD/$(basename "${TEX%.tex}").log" | head -40 || true
if [ "$TEX" = paper/main.tex ] && [ "$OUT" != paper/main.pdf ]; then cp "$OUT" paper/main.pdf; fi
echo "built $OUT ($(du -h "$OUT" | cut -f1))"
