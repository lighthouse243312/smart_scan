#!/bin/bash
# runeval3.sh <tag> "<args>": harness mask (no erase) on every batch3 page -> eval3/<tag>/<page>.png
H=/sdcard/Android/data/com.beacon.smartScan/files/harness
B="/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3"
OUT="/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/scratchpad/eval3/$1"
mkdir -p "$OUT"
for f in "$B"/*.png; do
  p=$(basename "$f" .png)
  adb -s R5CR60GQSZX push "$f" $H/$p.png >/dev/null; adb -s R5CR60GQSZX shell chmod 666 $H/$p.png
  adb -s R5CR60GQSZX shell am instrument -w -e dir harness -e input $p.png -e method segmentation -e erase 0 -e tag _$1 $2 com.beacon.smartScan.test/com.example.beacon_smart_scan.InkHarness 2>&1 | grep -E "FAIL" | head -2
  adb -s R5CR60GQSZX pull $H/${p}_$1_mask.png "$OUT/$p.png" >/dev/null 2>&1 || echo "no mask $p"
done
echo "done $1: $(ls "$OUT" | wc -l)"
