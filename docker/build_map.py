#!/usr/bin/env python3
"""Build a mesh map with the authors' src/build_mesh_map.py, without its viewer and with paths from the command line.

In a container with a CPU limit set OMP_NUM_THREADS to that limit: Open3D's Poisson solver is several times slower
when it starts one thread per core of the host.
"""
import argparse
import os
import sys

import yaml

REPO = os.environ.get("RANGE_MCL_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="sequence folder with velodyne/, poses.txt and calib.txt")
    parser.add_argument("--mesh", required=True, help="mesh file to write, .ply")
    parser.add_argument("--scans", type=int, default=-1, help="use only the first scans (default: all)")
    args = parser.parse_args()
    with open(os.path.join(REPO, "config", "build_map.yml")) as stream:
        config = yaml.safe_load(stream)
    config.update(scan_folder=os.path.join(args.data, "velodyne"), pose_file=os.path.join(args.data, "poses.txt"),
                  calib_file=os.path.join(args.data, "calib.txt"), mesh_file=args.mesh, n_scans=args.scans,
                  visualize=False)
    sys.path.insert(0, os.path.join(REPO, "src"))
    import build_mesh_map
    build_mesh_map.main(config)


if __name__ == "__main__":
    main()
