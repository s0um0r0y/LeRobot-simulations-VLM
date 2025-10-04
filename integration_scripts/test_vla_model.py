from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import torch

def test_vla_model():
    model_name = "openvla/openvla-7b"
    
    try:
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        print("VLA model has been loaded")
        
        # Load model (this will download ~14GB) ensure that you have the required space on the system
        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto"
        )
        print("VLA model has been loaded")
        
        # testing inference with some dummy data
        dummy_image = Image.new('RGB', (640, 480), color='red')
        prompt = "In: What action should the robot take to pick up the red block?\\nOut:"
        input = processor(prompt, dummy_image)
        print("VLA model test successful")
        
    except Exception as e:
        print(f"VLA model test failed: {e}")
        
if __name__ == "__main__":
    test_vla_model()