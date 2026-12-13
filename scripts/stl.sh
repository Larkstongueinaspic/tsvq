#!/usr/bin/env bash
# Stanford archive, MD5 values cross-checked against torchvision/datasets/stl10.py.
set -euo pipefail
mkdir -p data
cd data
archive=stl10_binary.tar.gz
if [[ ! -e $archive ]]; then
    mkdir -p stl-parts
    seq 0 52 | xargs -P 10 -n 1 bash -eu -c '
        start=$(($1 * 50000000))
        stop=$((start + 49999999))
        if (( stop >= 2640397119 )); then stop=2640397118; fi
        printf -v path "stl-parts/part-%02d" "$1"
        if [[ ! -f $path || $(stat -c %s "$path") != $((stop-start+1)) ]]; then
            curl -fsSL --retry 4 --speed-time 45 --speed-limit 1024 \
              --range "$start-$stop" https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz -o "$path.tmp"
            test "$(stat -c %s "$path.tmp")" = "$((stop-start+1))"
            mv "$path.tmp" "$path"
        fi
        echo "$path ready"
    ' _
    cat stl-parts/part-{00..52} > "$archive.part"
    echo "91f7769df0f17e558f3565bffb0c7dfb  $archive.part" | md5sum -c -
    mv "$archive.part" "$archive"
    rm stl-parts/part-{00..52}
fi
echo "91f7769df0f17e558f3565bffb0c7dfb  $archive" | md5sum -c -
tar -xzf "$archive" stl10_binary/{test,unlabeled}_X.bin
echo '7f263ba9f9e0b06b93213547f721ac82  stl10_binary/test_X.bin
5242ba1fed5e4be9e1e742405eb56ca4  stl10_binary/unlabeled_X.bin' | md5sum -c -
