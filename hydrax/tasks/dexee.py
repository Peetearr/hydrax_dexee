import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from hydrax import ROOT
from hydrax.task_base import Task

class Dexee(Task):
    """An inverted pendulum swingup task."""

    def __init__(self) -> None:
        """Load the MuJoCo model and set task parameters."""
        mj_model = mujoco.MjModel.from_xml_path(
            ROOT + "/models/dexee/scene.xml"
        )
        self.cube_position_sensor = mujoco.mj_name2id(
            mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "WRJTx_pos"
        )
        super().__init__(mj_model)
    
    def _distance_to_upright(self, state: mjx.Data) -> jax.Array:
        """Get a measure of distance to the upright position."""
        # theta1 = state.qpos[0] 
        # theta2 = state.qpos[1]
        # theta3 = state.qpos[2]
        # sensor_adr = self.model.sensor_adr[self.cube_position_sensor]
        # return state.sensordata[sensor_adr: sensor_adr+1]
        return state.qpos[0]

    def running_cost(self, state: mjx.Data, control: jax.Array) -> jax.Array:
        """The running cost ℓ(xₜ, uₜ)."""
        dist = self._distance_to_upright(state)
        theta_dot_cost = dist - 2.0
        # control_cost = 0.001 * jnp.sum(jnp.square(control))
        total_cost = theta_dot_cost
        # total_cost = 0
        return total_cost

    def terminal_cost(self, state: mjx.Data) -> jax.Array:
        """The terminal cost ϕ(x_T)."""
        # theta_cost = self._distance_to_upright(state)
        # theta_dot_cost = 0.01 * jnp.square(state.qvel[0])
        theta_cost = 1
        theta_dot_cost = 0
        return theta_cost + theta_dot_cost
