"""Visual PointMaze: OGBench pointmaze-giant with OGBench's visual-antmaze observation (64x64, agent-tracking
'back' camera). Dynamics, maze, tasks and dataset are OGBench's unchanged; the only addition is the ant's camera
(same world-frame placement: the ant torso sits at z=0.75, the point at z=0) on the point's torso, since point.xml
ships without one. Partial observability (local view of a giant maze) as in visual-antmaze."""
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
from ogbench.locomaze import point  # noqa: E402
from ogbench.locomaze.maze import make_maze_env  # noqa: E402

XML = str(Path(__file__).resolve().parent / "assets/point_visual.xml")


def make_env(maze_type="giant", width=64, height=64):
    old = point.PointEnv.xml_file
    point.PointEnv.xml_file = XML
    try:
        return make_maze_env("point", "maze", maze_type=maze_type, ob_type="pixels", render_mode="rgb_array",
                             width=width, height=height, camera_name="back")
    finally:
        point.PointEnv.xml_file = old
