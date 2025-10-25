import pybullet as p, pybullet_data
import numpy as np, cv2, time, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

class SO101PickPlaceEnv:
    def __init__(self, urdf_path="/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/URDF/so101_new_calib.urdf",
                 policy_id="lerobot/smolvla_base"):
        p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0,0,-9.81)
        plane = p.loadURDF("plane.urdf")
        
        # need to find URDF for this
        # p.loadURDF("assets/table/table.urdf", [0.5, 0, 0])
        
        # load objects like black marker and white bowl
        self.marker_id = p.loadURDF("/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/custom_URDF/black_cylinder.urdf",[0.7, 0, 0.01])
        self.bowl_id = p.loadURDF("/home/soumoroy/LeRobot-simulations-VLM/pybullet_sim/custom_URDF/white_bowl.urdf",[0.9, 0, 0.0])
        
        # Robot
        self.robot_id = p.loadURDF(urdf_path, [0.5, 0, 0], useFixedBase=True)
        
        # smolvla policy
        self.processor = AutoProcessor.from_pretrained(policy_id, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(policy_id,
                                                            torch_dtype=torch.float16,
                                                            device_map="auto",
                                                            trust_remote_code=True)
        
    def get_obs(self):
        view_matrix = p.computeViewMatrixFromYawPitchRoll([0.5, 0, 0.2],
                                                          distance=0.6,
                                                          yaw=60,
                                                          pitch=-30,
                                                          roll=0,
                                                          upAxisIndex=2)
        proj_matrix = p.computeProjectionMatrixFOV(fov=60,
                                                   aspect=1.3,
                                                   nearVal=0.01,
                                                   farVal=2.0)
        w, h, img, _, _ = p.getCameraImage(640, 
                                           480, 
                                           viewMatrix=view_matrix,
                                           projectionMatrix=proj_matrix)
        rgb = np.reshape(img, (h, w, 4))[:, :, :3]
        joints = np.array([p.getJointState(self.robot_id, j)[0]
                           for j in range(p.getNumJoints(self.robot_id))]) 
        return rgb, joints
    
    def apply_action(self, actions):
        for j, val in enumerate(actions):
            p.setJointMotorControl2(self.robot_id,
                                    j,
                                    p.POSITION_CONTROL,
                                    targetPosition=val,
                                    force=1.0)
            
        for _ in range(5):
            p.stepSimulation()
            time.sleep(1/120)
            
    def step_policy(self, instruction="Pick up the black marker and place it in the white bowl"):
        rgb, joints = self.get_obs()
        image = Image.fromarray(rgb[...,::-1])
        prompt = f"In: {instruction}\\nOut:"
        inputs = self.processor(prompt, image)
        with torch.no_grad():
            act = self.model.predict_action(**inputs,
                                            unnorm_key='bridge_orig',
                                            do_sample=False)
        self.apply_action(act.cpu().numpy())
        return act.cpu().numpy()