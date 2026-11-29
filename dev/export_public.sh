#!/bin/bash
# Development repository only (not exported).
# Refresh the working tree of the public repository (a separate git repository without this one's history) with the
# public release: every file this repository tracks or would track (.gitignore), except dev/, plus trained_models/
# (rebuild it first with dev/make_trained_models.sh when runs change). Everything in the public working tree except
# its .git/ is replaced, so files deleted here disappear there too. Commit in the public repository afterwards.
#
# Usage: bash dev/export_public.sh <public repository folder>
set -eu
[ $# -eq 1 ] || { echo "usage: $0 <public repository folder>"; exit 1; }
DST=$(realpath -m "$1")
cd "$(dirname "$0")/.."
SRC=$(pwd)
case "$DST/" in "$SRC/"*) echo "the public repository must be outside $SRC"; exit 1;; esac
[ -d trained_models ] || { echo "trained_models/ missing: bash dev/make_trained_models.sh"; exit 1; }

LIST=$(mktemp)
{
  # tracked or untracked-but-not-ignored files that exist, minus tracked files the .gitignore now ignores
  comm -23 <(git ls-files --cached --others --exclude-standard | sort -u) \
           <(git ls-files --cached --ignored --exclude-standard | sort -u) \
    | grep -v '^dev/' | while IFS= read -r f; do [ -f "$f" ] && printf '%s\n' "$f"; done
  find trained_models -type f
} > "$LIST"

mkdir -p "$DST"
find "$DST" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
tar -cf - -T "$LIST" | tar -xf - -C "$DST"
echo "exported $(wc -l < "$LIST") files to $DST"
rm -f "$LIST"
