"""Open ATTER in the MuJoCo viewer, holding the standing pose.

Usage: python scripts/view.py [v1]
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]


def main(version="v1"):
    model = mujoco.MjModel.from_xml_path(str(ROOT / "robots" / version / "mjcf" / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.perf_counter() - start)))


if __name__ == "__main__":
    main(*sys.argv[1:2])
