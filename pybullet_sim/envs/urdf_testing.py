import pybullet as p, time
p.connect(p.GUI)
p.setGravity(0,0,-9.81)
robot = p.loadURDF("/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/lerobot_URDF/so101_new_calib.urdf", basePosition=[0,0,0],
                   useFixedBase=True)
black_cylinder = p.loadURDF("/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/custom_URDF/black_cylinder.urdf", basePosition=[0.25,0,0],
                   useFixedBase=True)
white_bowl = p.loadURDF("/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/custom_URDF/white_bowl.urdf", basePosition=[0.5,0,0],
                   useFixedBase=True)
for _ in range(1000):
    p.stepSimulation()
    time.sleep(1/60)