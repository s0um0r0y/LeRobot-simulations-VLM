import pybullet as p, time
p.connect(p.GUI)
p.setGravity(0,0,-9.81)
robot = p.loadURDF("/home/soumoroy/LeRobot-simulations-VLM/mujoco_sim/URDF/so101_new_calib.urdf", basePosition=[0,0,0],
                   useFixedBase=True)
for _ in range(1000):
    p.stepSimulation()
    time.sleep(1/60)