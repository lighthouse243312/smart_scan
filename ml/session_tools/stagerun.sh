#!/bin/bash
# stagerun.sh <page>: harness with stage dumps -> work/st/<page>_st_*.png
H=/sdcard/Android/data/com.beacon.smartScan/files/harness
adb shell am instrument -w -e dir harness -e input $1.png -e method segmentation -e erase 0 -e tag _st -e stages 1 -e layers 1 $2 com.beacon.smartScan.test/com.example.beacon_smart_scan.InkHarness 2>&1 | grep -vE "^$|INSTRUMENTATION" | tail -12
for f in color_hw color_print color_overlap model_hw s1_colour s2_vote s3_finish s4_isolated s5_tick s6_arcs s7_csplit s8_loops s9_fontvote s10_sx mask; do adb pull $H/$1_st_$f.png work/st/ >/dev/null 2>&1; done
