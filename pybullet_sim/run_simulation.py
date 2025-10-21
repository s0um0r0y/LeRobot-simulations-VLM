from envs.so101_pybullet_env import SO101PickNPlaceEnv
import time

env = SO101PickNPlaceEnv(
    urdf_path="assets/so101/so101.urdf",
    policy_id="saivishwak/smolvla_v2"
)

for step in range(1000):
    actions = env.step_policy()
    if step % 10 == 0:
        print("Applied actions:", actions)
    time.sleep(0.05)