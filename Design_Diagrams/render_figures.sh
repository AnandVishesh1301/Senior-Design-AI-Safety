#!/bin/sh
# Renders the D1 figure sources (HTML) to PNG with headless Chrome.
# Usage: sh render_figures.sh   (run from Design_Diagrams/)
CHROME="${CHROME:-$HOME/.cache/puppeteer/chrome/mac_arm-131.0.6778.204/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing}"
DIR="$(cd "$(dirname "$0")" && pwd)"
# source name, output name, width and height (canvas size in the HTML)
for spec in "D1_Data_Model D1_Figure1_Data_Model 1520 470" \
            "D1_Call_Sequence D1_Figure2_Reading_Flow 1520 920"; do
  set -- $spec
  "$CHROME" --headless=new --disable-gpu --hide-scrollbars \
    --force-device-scale-factor=2 --window-size="$3,$(($4 + 220))" \
    --screenshot="$DIR/$2.png" "file://$DIR/$1.html"
  # The window is taller than the canvas, so crop to the canvas (2x scale).
  python3 -c "from PIL import Image; import sys; p = sys.argv[1]; Image.open(p).crop((0, 0, 2 * int(sys.argv[2]), 2 * int(sys.argv[3]))).save(p)" "$DIR/$2.png" "$3" "$4"
done
