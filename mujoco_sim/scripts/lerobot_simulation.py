import mujoco
import mediapy as media
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image
import cv2
import yaml

def load_config(config_path="/home/soumoroy/LeRobot-simulations-VLM/config/config.yml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)
    
def get_observation(model, data, renderer):
    renderer.update_scene(data, camera="policy_camera")
    img = renderer.render()
    img_resized = cv2.resize(img, (256,256))
    pil_img = Image.fromarray(img_resized)
    return pil_img

def main():
    try:
        config = load_config()
    except FileNotFoundError:
        print("Error: config.yml was not found")
        
    sim_config = config['simulation']
    policy_config = config['policy']
    camera_config = config['camera']
    
    try:
        model = mujoco.MjModel.from_xml_path(sim_config['xml_path'])
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"Error loading MuJoCo model: {e}")
        print(f"Please ensure '{sim_config['xml_path']}' exists and is configured correctly.")
        return
        
    renderer = mujoco.Renderer(model, height=camera_config['height'], width=camera_config['width'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    policy = SmolVLAPolicy.from_pretrained(policy_config['hf_repo_id'])
    policy.to(device)
    policy.eval()
    
    # need to check this line might throw an error
    dataset = LeRobotDataset(policy_config['hf_repo_id'])
    image_transform = dataset.transform
    
    frames = []
    mujoco.mj_resetData(model, data)
    
    ctrl_target = data.ctrl.copy()
    sim_time = 0.0
    policy_update_time = 0.0
    
    print("starting simulation")
    
    while sim_time < sim_config['duration_sec']:
        if sim_time >= policy_update_time:
            img_raw = get_observation(model, data, renderer, "policy_camera")
            pil_img = Image.fromarray(img_raw)
            img_tensor = image_transform(pil_img).to(device)
            
            # policy input
            obs = {
                "observation.image": img_tensor.unsqueeze(0),
                "instruction": [policy_config['instruction_prompt']],
            }
            
            with torch.no_grad():
                action_dict = policy.select_action(obs)
                
            action = action_dict["action_predcited"][0].cpu().numpy()
            if action.shape[0] != model.nu:
                print(f"Action dimension mismatch Policy output: {action.shape[0]}, Model controls: {model.nu}")
                break
            
            ctrl_target = action
            policy_update_time += 1.0 / policy_config['frequency_hz']
          
        # applying the action    
        data.ctrl[:] = ctrl_target
        mujoco.mj_step(model, data)
        sim_time = data.time
        
        if len(frames) < sim_time*60:
            frames.append(get_observation(model, data, renderer))
        
    print("Simulation finished. Saving video")
    media.write_video("simulation_output.mp4", frames, fps=60)
    print("Video saved to simulation_output.mp4")
    
if __name__ == "__main__":
    main()