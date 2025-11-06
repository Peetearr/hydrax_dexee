import argparse

import mujoco
import numpy as np

from hydrax.algs import MPPI, PredictiveSampling, CEM
from hydrax.simulation.deterministic import run_interactive
from hydrax.tasks.probe import Probe

"""
Run an interactive simulation of the pendulum swingup task.
"""

# Define the task (cost and dynamics)
task = Probe()

ctrl = CEM(
    task,
    num_samples=128,
    num_elites=5,
    sigma_start=0.5,
    sigma_min=0.5,
    num_randomizations=8,
    plan_horizon=0.25,
    spline_type="zero",
    num_knots=4,
)

# Define the model used for simulation
mj_model = task.mj_model

# Set the initial state
mj_data = mujoco.MjData(mj_model)
mj_data.qpos[:] = np.array([0.0]*len(mj_data.qpos))
mj_data.qvel[:] = np.array([0.0]*len(mj_data.qvel))

# Run the interactive simulation
run_interactive(
    ctrl,
    mj_model,
    mj_data,
    frequency=50,
    # fixed_camera_id=0,
    show_traces=False,
    max_traces=1,
)
