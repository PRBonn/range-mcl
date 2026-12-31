#!/usr/bin/env python3
"""Run the authors' src/main_range_mcl.py unchanged and headless, with a chosen seed, start frame and particle count.

Only three things are replaced, all outside the filter: the GLFW window (egl_window.py), the picture drawn for every
frame (kept with --plots), and the fixed random seed 0 (same result as upstream with --seed 0).
"""
import argparse
import importlib
import os
import runpy
import sys

import yaml

REPO = os.environ.get("RANGE_MCL_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="sequence folder with velodyne/, poses.txt and calib.txt")
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--map-data", help="folder with the poses.txt/calib.txt of the map (default: --data)")
    parser.add_argument("--out", required=True, help="result file, .npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--particles", type=int, default=10000)
    parser.add_argument("--global-localization", action="store_true", help="no prior on the start pose")
    parser.add_argument("--individual", action="store_true", help="render one particle at a time, not instanced")
    parser.add_argument("--plots", action="store_true", help="keep the authors' plot of every frame (slow)")
    return parser.parse_args()


def main():
    args = parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    data, map_data = os.path.abspath(args.data), os.path.abspath(args.map_data or args.data)

    with open(os.path.join(REPO, "config", "localization.yml")) as stream:
        config = yaml.safe_load(stream)
    config.update(scan_folder=os.path.join(data, "velodyne"), map_file=os.path.abspath(args.mesh),
                  map_pose_file=os.path.join(map_data, "poses.txt"),
                  map_calib_file=os.path.join(map_data, "calib.txt"),
                  pose_file=os.path.join(data, "poses.txt"), calib_file=os.path.join(data, "calib.txt"),
                  result_path=out, visualize=False, start_idx=args.start, numParticles=args.particles,
                  pose_tracking=not args.global_localization)
    config["range_image"]["render_instanced"] = not args.individual
    config_file = out.replace(".npz", ".yml")
    with open(config_file, "w") as stream:
        yaml.safe_dump(config, stream)

    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [os.path.join(REPO, "src"), os.path.dirname(os.path.abspath(__file__))]
    os.chdir(os.path.dirname(out))  # main_range_mcl.py writes loc_plots/ into the current folder

    import numpy as np
    import egl_window
    import map_renderer
    import motion_model
    import vis_loc_result

    importlib.import_module("initialization")  # sets the seed 0 when first imported, so before our own seed
    map_renderer.OffscreenWindow = egl_window.OffscreenWindow
    if not args.plots:
        vis_loc_result.save_loc_result = lambda *unused: None

    upstream_commands = motion_model.gen_commands

    def gen_commands(poses):
        commands = upstream_commands(poses)
        np.save(out.replace(".npz", "_commands.npy"), commands)  # for the dead-reckoning comparison
        return commands

    motion_model.gen_commands = gen_commands
    np.random.seed(args.seed)
    script = os.path.join(REPO, "src", "main_range_mcl.py")
    sys.argv = [script, config_file]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
