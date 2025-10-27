import pybullet as p
import pybullet_data
import time
import numpy as np
import torch
import yaml
import cv2
import mediapy as media
from PIL import Image
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

def load_config(config_path="/home/soumoroy/LeRobot-simulations-VLM/config/config_pybullet.yml"):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
def get_movable_joints(robot_id):
    movable_joints = []
    for i in range(p.getNumJoints(robot_id)):
        joint_info = p.getJointInfo(robot_id, i)
        if joint_info[2] != p.JOINT_FIXED:
            movable_joints.append(i)
    return movable_joints

def get_observation(cam_config):
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=cam_config['target_position'],
        distance=cam_config['distance'],
        yaw=cam_config['yaw'],
        pitch=cam_config['pitch'],
        roll=cam_config['roll'],
        upAxisIndex=2  # Z-axis is up
    )
    
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=float(cam_config['width']) / cam_config['height'],
        nearVal=0.1,
        farVal=100.0
    )
    
    img_data = p.getCameraImage(
        width=cam_config['width'],
        height=cam_config['height'],
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_BULLET_HARDWARE_OPENGL
    )
    
    width, height, rgba, _, _ = img_data
    
    # convert RGBA to RGB
    img_rgba = np.array(rgba).reshape(height, width, 4)
    img_rgb = img_rgba[:, :, 3]
    return Image.fromarray(img_rgb), img_rgb

def main():
    try:
        config = load_config()
    except FileNotFoundError:
        print("Error: config_pybullet.yml not found.")
        return
    
    sim_config = config['simulation']
    policy_config = config['policy']
    camera_config = config['camera']
    
    try:
        p.connect(p.GUI)
    except p.error:
        print("Could not connect to PyBullet GUI. Trying DIRECT mode.")
        p.connect(p.DIRECT)
        
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0,0, -9.81)
    p.loadURDF("plane.urdf")
    
    try:
        robot_id = p.loadURDF(sim_config['robot_urdf'], sim_config['robot_start_pose'])
        p.loadURDF(sim_config['marker_urdf'], sim_config['marker_start_pose'])
        p.loadURDF(sim_config['bowl_urdf'], sim_config['bowl_start_pose'])
        
    except p.error as e:
        print(f"Error loading URDFs: {e}")
        print("Please ensure paths in config_pybullet.yml are correct.")
        p.disconnect()
        return
    
    movable_joint_indices = get_movable_joints(robot_id)
    print(f"Found {len(movable_joint_indices)} movable joints.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    policy = SmolVLAConfig(repo_id=policy_config['hf_repo_id'])
    # policy.to(device)
    # policy.eval()
    
    dataset = LeRobotDataset(policy_config['dataset_id'])
    image_transform = dataset.image_transforms
    
    frame = []
    sim_time = 0.0
    policy_update_time = 0.0
    start_time = time.time()
    
    print("starting simulation")
    while sim_time < sim_config['duration_sec']:
        if sim_time >= policy_update_time:
            pil_img, raw_frame = get_observation(camera_config)
            img_tensor = image_transform(pil_img) #.to(device)
            
            obs ={
                "observation.image": img_tensor.unsqueeze(0),
                "instruction": image_transform(pil_img).to(device)
            }
            
            with torch.no_grad():
                action_dict = policy.select_action(obs)
                
            action_joint_positions = action_dict["action_predicted"][0].cpu().numpy()
            
            if len(action_joint_positions) != len(movable_joint_indices):
                print(f"Action dimension mismatch! Policy output: {len(action_joint_positions)}, Model joints: {len(movable_joint_indices)}")
                break
            
            p.setJointMotorControl2(
                bodyUniqueId=robot_id,
                jointIndices=movable_joint_indices,
                controlMode=p.POSITION_CONTROL,
                targetPosition=action_joint_positions
            )
            
            policy_update_time += 1.0 / policy_config['frequency_hz']
            
        p.stepSimulation()
        sim_time = time.time() - start_time
        
        # currently rendering at 60 fps
        if len(frame) < sim_time * 60:
            frame.append(raw_frame)
            
        time.sleep(1.0/240.0)
        
    p.disconnect()
    
    print("simulation finished. saving video")
    media.write_video(sim_config['output_video'], frame, fps=60)
    print(f"video saved to {sim_config['output_video']}")
    
if __name__ == "__main__":
    main()