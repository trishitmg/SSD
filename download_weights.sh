#!/usr/bin/env bash
set -euo pipefail

BASE_URL="https://huggingface.co/metrossd/MetroSSD/resolve/main"
mkdir -p pretrained

for model in metrossd dsgssd; do
    for mode in color gray; do
        file="${model}_${mode}.pth"
        if [ -s "pretrained/${file}" ]; then
            echo "pretrained/${file} already exists, skipping."
            continue
        fi
        echo "Downloading ${file} ..."
        curl -fL --retry 3 -o "pretrained/${file}" "${BASE_URL}/${file}"
    done
done

ls -lh pretrained
