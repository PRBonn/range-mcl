#!/bin/bash
# Fetch the authors' KITTI 07 demo data (mesh map 68 MB, scans 1.46 GB) into the folder given as $1.
set -euo pipefail
target="${1:?usage: fetch_data.sh <data folder>}"
base=https://www.ipb.uni-bonn.de/html/projects/range-mcl
mkdir -p "$target"
cd "$target"
if [ ! -f mesh_kitti_07.ply ]; then
  curl -fL --retry 5 -C - -o mesh_kitti_07.ply.part "$base/mesh_kitti_07.ply"
  mv mesh_kitti_07.ply.part mesh_kitti_07.ply
fi
if [ ! -f 07/poses.txt ]; then
  curl -fL --retry 5 -C - -o kitti-07.zip "$base/kitti-07.zip"
  unzip -q -o kitti-07.zip
  rm kitti-07.zip
fi
