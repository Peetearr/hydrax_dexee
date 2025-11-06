import mujoco
import mujoco.viewer
import numpy as np
import sys
import time

model1 = mujoco.MjModel.from_xml_path('hydrax/models/dexee/scene.xml')
data1 = mujoco.MjData(model1)

model2 = mujoco.MjModel.from_xml_path('hydrax/models/cube/scene.xml')
data2 = mujoco.MjData(model2)
flag = False
with mujoco.viewer.launch_passive(model1, data1) as viewer:
  while viewer.is_running():
    
    mujoco.mj_step(model1, data1)
    if not flag:
        print(data1.qpos[0])
        flag = True
    time.sleep(.02)
    viewer.sync()