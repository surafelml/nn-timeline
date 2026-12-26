#!/usr/bin/env bash
# Notes integrity check: render the Quarto book and run static checks.
# Usage: conda activate nn-timeline && scripts/check.sh
# Exit codes: 0 all checks passed, 1 a check failed, 2 environment/setup problem.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NOTES="$ROOT/notes"
SITE="$ROOT/_site"   # notes/_quarto.yml sets output-dir: ../_site
LOG="$(mktemp)" || { echo "cannot create temp file" >&2; exit 2; }
trap 'rm -f "$LOG"' EXIT

# Known-benign render log lines; one pattern per entry, with the reason.
BENIGN=(
  "tinytex"                     # HTML-only build, no LaTeX needed
  "no TeX installation"         # same
  "Kernel is running over TCP"  # jupyter_client >= 8.7 notice on CI runners, not a render problem
)

# Pages with a known, tracked defect, exempt from the citation/xref checks until fixed.
# Remove an entry when its fix lands; the check then guards it like any other page.
KNOWN_ISSUES=(
  "landscape/transformer_era.html"  # 34 citations inside raw HTML do not resolve (tracker: CI/tooling log)
)

die() { echo "   SETUP ERROR: $*" >&2; exit 2; }

for cmd in quarto grep find; do
  command -v "$cmd" >/dev/null 2>&1 || die "'$cmd' not on PATH (activate the nn-timeline env)"
done
[ -f "$NOTES/_quarto.yml" ] || die "no notes/_quarto.yml under $ROOT"

fail=0

# output-dir sits outside notes/, so quarto cannot clean stale output itself and warns on
# every re-render. Start from an empty _site, but only if it is the gitignored build dir.
if [ -e "$SITE" ]; then
  [ "$SITE" = "$ROOT/_site" ] && git -C "$ROOT" check-ignore -q "$SITE" \
    || die "refusing to clear $SITE: not the gitignored build dir"
  rm -rf "$SITE"
fi

echo "==> quarto render"
if ! quarto render "$NOTES" --to html >"$LOG" 2>&1; then
  echo "   render FAILED"; tail -30 "$LOG"; exit 1
fi

[ -d "$SITE" ] || die "render succeeded but $SITE is missing"
html_count=$(find "$SITE" -name '*.html' | wc -l | tr -d ' ')
[ "$html_count" -gt 0 ] || die "no HTML in $SITE; checks below would pass vacuously"

benign_re=$(IFS='|'; echo "${BENIGN[*]}")
pages() { find "$SITE" -name '*.html' | grep -vF "$(printf '%s\n' "${KNOWN_ISSUES[@]}")"; }

echo "==> render warnings/errors"
if grep -iE "WARN|ERROR" "$LOG" | grep -viE "$benign_re"; then
  echo "   ^ warnings present"; fail=1
fi

echo "==> unresolved citations"
if pages | xargs grep -Eoh "\[@[A-Za-z0-9_:-]+\]" | sort -u | grep .; then
  echo "   ^ unresolved citations"; fail=1
fi

echo "==> unresolved cross-references"
if pages | xargs grep -Eoh "\?@[A-Za-z0-9_:-]+" | sort -u | grep .; then
  echo "   ^ unresolved cross-references"; fail=1
fi

echo "==> executable code cells (no errors)"
if pages | xargs grep -lE "cell-output-error|Traceback \(most recent call last\)" | grep .; then
  echo "   ^ code cell errors"; fail=1
fi

for page in "${KNOWN_ISSUES[@]}"; do
  [ -f "$SITE/$page" ] || echo "   note: known-issue page $page no longer exists; drop it from KNOWN_ISSUES"
done
echo "   exempt (known issues): ${#KNOWN_ISSUES[@]} page(s)"

if [ "$fail" -eq 0 ]; then echo "ALL CHECKS PASSED ($html_count pages)"; else echo "CHECKS FAILED"; exit 1; fi
