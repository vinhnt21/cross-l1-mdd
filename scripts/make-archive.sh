#!/bin/sh
# Pack this folder without recordings, caches or corpora. Usage: scripts/make-archive.sh OUT.zip
set -e
cd "$(dirname "$0")/.."
find . -type f ! -path './.*' ! -path './data/*' ! -path './workdir/*' ! -path './results/*' ! -path './demo/data/*' ! -path '*__pycache__*' ! -name SHA256SUMS ! -name .DS_Store | LC_ALL=C sort > "${TMPDIR:-/tmp}/files.txt"
xargs shasum -a 256 < "${TMPDIR:-/tmp}/files.txt" > SHA256SUMS
echo ./SHA256SUMS >> "${TMPDIR:-/tmp}/files.txt"
rm -f "$1"
zip -q -X "$1" -@ < "${TMPDIR:-/tmp}/files.txt"
