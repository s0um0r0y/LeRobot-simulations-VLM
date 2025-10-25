from envs.so101_pybullet_env import SO101PickPlaceEnv
import time

env = SO101PickPlaceEnv(
    urdf_path="/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/lerobot_URDF/so101_new_calib.urdf",
    policy_id="lerobot/smolvla_base"
)

for step in range(1000):
    actions = env.step_policy()
    if step % 10 == 0:
        print("Applied actions:", actions)
    time.sleep(0.05)