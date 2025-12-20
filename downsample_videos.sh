#!/bin/bash

INPUT_DIR="./videos_high"
OUTPUT_DIR="./videos"

mkdir -p "$OUTPUT_DIR"

shopt -s nullglob
for file in "$INPUT_DIR"/*.{mp4,mkv,avi,mov,webm}; do
    [ -f "$file" ] || continue

    filename=$(basename "$file")

    safe_filename="${filename//\'/}"
    
    output_file="$OUTPUT_DIR/${safe_filename%.mp4}_480p.mp4"

    echo "Processing: $filename → $output_file"

    ffmpeg -i "$file" \
        -vf "scale=-2:480" \
        -c:v libx264 -preset medium -crf 23 -profile:v high -level 4.0 -pix_fmt yuv420p \
        -c:a aac -b:a 128k \
        "$output_file" -y
done

echo "✅ All videos downsampled and saved in $OUTPUT_DIR"