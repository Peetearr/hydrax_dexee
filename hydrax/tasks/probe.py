import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from hydrax import ROOT
from hydrax.task_base import Task


class Probe(Task):
    """An inverted pendulum swingup task."""

    def __init__(self) -> None:
        """Load the MuJoCo model and set task parameters."""
        mj_model = mujoco.MjModel.from_xml_path(
            ROOT + "/models/probe/scene.xml"
        )
        super().__init__(mj_model)

    def _distance_to_upright(self, state: mjx.Data) -> jax.Array:
        """Get a measure of distance to the upright position."""
        theta1 = state.qpos[0] - 0
        theta2 = state.qpos[1] - 0
        theta3 = state.qpos[2] - 0
        # print(state.qpos[:])
        # theta_err = theta**2
        theta_err = jnp.square(theta1) + jnp.square(theta2) + jnp.square(theta3)
        return theta_err

    def running_cost(self, state: mjx.Data, control: jax.Array) -> jax.Array:
        """The running cost ℓ(xₜ, uₜ)."""
        theta_cost = self._distance_to_upright(state)
        # theta_dot_cost = 0.01 * jnp.square(state.qvel[0])
        # control_cost = 0.001 * jnp.sum(jnp.square(control))
        # total_cost = theta_cost + theta_dot_cost + control_cost
        total_cost = theta_cost
        return total_cost

    def terminal_cost(self, state: mjx.Data) -> jax.Array:
        """The terminal cost ϕ(x_T)."""
        # theta_cost = self._distance_to_upright(state)
        # theta_dot_cost = 0.01 * jnp.square(state.qvel[0])
        theta_cost = 1
        theta_dot_cost = 0
        return theta_cost + theta_dot_cost
