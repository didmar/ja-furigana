#!/usr/bin/env bash
set -euo pipefail

# Build a clean, AMO-ready Firefox .xpi package (excludes local dev assets/ so weights
# download and cache automatically from https://huggingface.co/didmar/ja-furigana).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${ROOT_DIR}/extension"
DIST_DIR="${ROOT_DIR}/dist"

"${ROOT_DIR}/scripts/setup_extension.sh"

VERSION="$(python3 -c "import json; print(json.load(open('${EXT_DIR}/manifest.json'))['version'])")"
OUT_XPI="${DIST_DIR}/ja-furigana-${VERSION}.xpi"

mkdir -p "${DIST_DIR}"
rm -f "${OUT_XPI}"

python3 - "${EXT_DIR}" "${OUT_XPI}" <<'PY'
import sys
import zipfile
from pathlib import Path

ext_dir = Path(sys.argv[1])
out_xpi = Path(sys.argv[2])

skip_prefixes = ("assets/",)
skip_names = {".DS_Store", "Thumbs.db"}

count = 0
with zipfile.ZipFile(out_xpi, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for p in sorted(ext_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ext_dir).as_posix()
        if rel.startswith(skip_prefixes) or p.name in skip_names:
            continue
        zf.write(p, rel)
        count += 1

size_mb = out_xpi.stat().st_size / (1024 * 1024)
print(f"Built {out_xpi} ({size_mb:.2f} MB, {count} files)")
PY

echo ""
echo "Next steps to install permanently in Firefox:"
echo "  1. Upload ${OUT_XPI} to https://addons.mozilla.org/developers/addon/submit/distribution"
echo "     (choose 'On your own' for private self-signing or 'On this site' for public listing)."
echo "  2. Download the signed .xpi from AMO and drag it into Firefox."
