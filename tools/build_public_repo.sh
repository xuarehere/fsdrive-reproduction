#!/bin/bash
# build_public_repo.sh — generate the public release tree from the main project.
#
# WHY THIS EXISTS
#   The main repo (FSDrive) is the single source of truth. It also contains
#   vendor trees (LLaMA-Factory 27 MB, MoVQGAN 12 MB) and upstream code
#   (create_data/, tools/) that the upstream project publishes WITHOUT a
#   licence — those must not be redistributed in a public repo.
#
#   So the public repo is *generated*, never hand-edited. Edit the sources in
#   the main repo and re-run this script; there is no second copy to drift.
#
# USAGE
#   tools/build_public_repo.sh [target-dir]     # default: ../fsdrive-reproduction
#
# WHAT IS COPIED
#   public_release/   hand-authored public files (README, LICENSE, NOTICE, ...)
#   dev/              all scripts (authored by us), including dev/_skimage_shim/
#                     (our own equivalent implementation of skimage.draw.polygon /
#                     pytorch_lightning.Metric — it produced the published collision
#                     numbers on a machine without those packages)
#   docs/             all reports + figures (authored by us)
#   results/a100-sft/ inference outputs (authored by us) + the official-pipeline
#                     metrics and the GT-equivalence audit
#   configs/          our training config only
#
# WHAT IS NOT COPIED
#   dev/00-learn/     internal notes (not part of the reproduction)
#
# WHAT IS NOT COPIED
#   LLaMA-Factory/    becomes a submodule (Apache-2.0, pinned upstream)
#   MoVQGAN/          referenced via upstream MIV-XJTU/FSDrive (no licence)
#   create_data/      referenced via upstream MIV-XJTU/FSDrive (no licence)
#   tools/            referenced via upstream MIV-XJTU/FSDrive (no licence)

set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="${1:-$(dirname "$SRC")/fsdrive-reproduction}"

echo "=== Building public release ==="
echo "  source : $SRC"
echo "  target : $DST"
echo ""

# --- safety: refuse if upstream no-licence material would leak in ---
# Upstream MIV-XJTU/FSDrive publishes no licence. Check for its actual
# characteristic files, not just directory names — our own tools/ dir is fine
# (it holds build_public_repo.sh).
LEAK=""
[ -d "$DST/create_data" ] && LEAK="$LEAK create_data/"
[ -d "$DST/MoVQGAN" ] && LEAK="$LEAK MoVQGAN/"
[ -d "$DST/tools/evaluation" ] && LEAK="$LEAK tools/evaluation/"
[ -f "$DST/tools/match.py" ] && LEAK="$LEAK tools/match.py"
if [ -n "$LEAK" ]; then
  echo "❌ Refusing to build: upstream no-licence material present in target:$LEAK"
  echo "   MIV-XJTU/FSDrive publishes no licence — its code must be referenced,"
  echo "   not redistributed. Remove those paths from the target and re-run."
  exit 1
fi

# --- clean target (preserve .git if it exists) ---
if [ -d "$DST" ]; then
  find "$DST" -mindepth 1 -maxdepth 1 \
    ! -name '.git' ! -name '.gitmodules' -exec rm -rf {} +
else
  mkdir -p "$DST"
fi

# --- copy hand-authored public files ---
cp "$SRC"/public_release/README.md \
   "$SRC"/public_release/REPRODUCE.md \
   "$SRC"/public_release/AUDIT_ADDENDUM.md \
   "$SRC"/public_release/LICENSE \
   "$SRC"/public_release/NOTICE \
   "$SRC"/public_release/CITATION.cff \
   "$SRC"/public_release/requirements.txt \
   "$SRC"/public_release/.gitmodules \
   "$SRC"/public_release/.gitignore \
   "$DST"/ 2>/dev/null || {
     # .gitignore may be absent; copy the rest regardless
     cp "$SRC"/public_release/README.md "$SRC"/public_release/REPRODUCE.md \
        "$SRC"/public_release/AUDIT_ADDENDUM.md \
        "$SRC"/public_release/LICENSE "$SRC"/public_release/NOTICE \
        "$SRC"/public_release/CITATION.cff "$SRC"/public_release/requirements.txt \
        "$SRC"/public_release/.gitmodules "$DST"/
   }

# --- copy our own material ---
mkdir -p "$DST/dev" "$DST/docs" "$DST/results" "$DST/configs" "$DST/tools"
# dev/_skimage_shim/ IS shipped: it is our own code and it is what produced the
# published collision numbers on a machine without scikit-image/pytorch_lightning.
# dev/00-learn/ is NOT shipped: internal notes, not part of the reproduction.
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '*.old.*' \
      --exclude '00-learn/' --exclude '04-tmux-id.md' \
      "$SRC/dev/" "$DST/dev/"
rsync -a --exclude '__pycache__' \
      "$SRC/docs/" "$DST/docs/"
rsync -a --exclude 'val_cot_motion_enriched.json' \
          --exclude 'figures_official/' \
      "$SRC/results/a100-sft/" "$DST/results/a100-sft/"
# 官方 pipeline 复算产物（官方 GT 口径 L2 + 碰撞率）与 GT 等价性核对结果
for f in metrics_official_convention.json gt_equivalence.json; do
  [ -f "$SRC/results/official_metrics_local/$f" ] && \
    cp "$SRC/results/official_metrics_local/$f" "$DST/results/a100-sft/$f"
done
cp "$SRC/configs/sft_full_a100_fulldata.yaml" "$DST/configs/"
cp "$SRC/tools/build_public_repo.sh" "$DST/tools/"

# --- submodule placeholder ---
mkdir -p "$DST/LLaMA-Factory"

# --- report ---
echo ""
echo "=== Public tree ==="
du -sh "$DST"
find "$DST" -type f -not -path '*/.git/*' | wc -l | xargs echo "  files:"
echo ""
echo "Included:"
echo "  README.md REPRODUCE.md LICENSE NOTICE CITATION.cff requirements.txt"
echo "  dev/ ($(ls "$DST/dev"/*.py 2>/dev/null | wc -l) scripts)"
echo "  docs/ ($(find "$DST/docs" -name '*.md' | wc -l) reports, $(find "$DST/docs" -name '*.png' | wc -l) figures)"
echo "  results/a100-sft/ ($(ls "$DST/results/a100-sft" | wc -l) files)"
echo "  configs/sft_full_a100_fulldata.yaml"
echo ""
echo "Referenced but NOT redistributed (clone MIV-XJTU/FSDrive):"
echo "  create_data/  tools/  MoVQGAN/"
echo ""
echo "Submodule:"
echo "  LLaMA-Factory -> https://github.com/hiyouga/LLaMA-Factory (Apache-2.0)"
echo ""
echo "Next:  cd '$DST' && git add -A && git commit -m '...' && git remote add origin <url>"
