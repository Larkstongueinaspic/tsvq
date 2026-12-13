#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
cd data
archive=cifar-10-binary.tar.gz
if [[ ! -e $archive ]]; then
    curl -fLSs --retry 3 https://www.cs.toronto.edu/~kriz/$archive -o "$archive.part"
    echo "c32a1d4ab5d03f1284b67883e8d87530  $archive.part" | md5sum -c -
    mv "$archive.part" "$archive"
fi
echo "c32a1d4ab5d03f1284b67883e8d87530  $archive" | md5sum -c -
tar -xzf "$archive" cifar-10-batches-bin/{data_batch_1,test_batch}.bin
