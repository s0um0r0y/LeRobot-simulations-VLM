from envs.so101_pybullet_env import SO101PickNPlaceEnv
import time

env = SO101PickNPlaceEnv(
    urdf_path="/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/URDF/so101_new_calib.urdf",
    policy_id="saivishwak/smolvla_v2"
)

for step in range(1000):
    actions = env.step_policy()
    if step % 10 == 0:
        print("Applied actions:", actions)
    time.sleep(0.05)