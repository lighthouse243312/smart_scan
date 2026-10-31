#!/bin/bash
# runerase.sh <tag> "<args>" pages...: full erase on given batch3 pages -> erase/<tag>/<page>.png (+ _mask)
H=/sdcard/Android/data/com.beacon.smartScan/files/harness
B="/Users/dangnguyen/Downloads/Projects/smart scan/ml/real/batch3"
OUT="/Users/dangnguyen/Downloads/Projects/smart scan/ml/session_tools/work/scratchpad/erase/$1"
mkdir -p "$OUT"; T=$1; A=$2; shift 2
for p in "$@"; do
  adb -s R5CR60GQSZX push "$B/$p.png" $H/$p.png >/dev/null; adb -s R5CR60GQSZX shell chmod 666 $H/$p.png
  adb -s R5CR60GQSZX shell am instrument -w -e dir harness -e input $p.png -e method segmentation -e tag _$T $A com.beacon.smartScan.test/com.example.beacon_smart_scan.InkHarness 2>&1 | grep -E "FAIL" | head -2
  adb -s R5CR60GQSZX pull $H/${p}_${T}_erased.png "$OUT/$p.png" >/dev/null 2>&1 || echo "no erase $p"
  adb -s R5CR60GQSZX pull $H/${p}_${T}_mask.png "$OUT/${p}_mask.png" >/dev/null 2>&1
done
echo "done $T"
