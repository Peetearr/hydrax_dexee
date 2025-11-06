import argparse

import mujoco
import numpy as np

from hydrax.algs import MPPI, PredictiveSampling, CEM
from hydrax.simulation.deterministic import run_interactive
from hydrax.tasks.dexee import Dexee

"""
Run an interactive simulation of the pendulum swingup task.
"""

import os
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'

# Define the task (cost and dynamics)
task = Dexee()

ctrl = PredictiveSampling(
    task,
    num_samples=16,
    noise_level=0.2,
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
    fixed_camera_id=None,
    show_traces=False,
    max_traces=1,
)