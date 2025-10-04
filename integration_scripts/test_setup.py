import sys
import importlib
import torch

def test_import():
    # need these packages as of now will add more later
    packages = [
        'torch', 'transformers', 'langchain', 'langgraph',
        'PIL', 'cv2', 'numpy'
    ]
    
    for package in packages:
        try:
            importlib.import_module(package)
        except ImportError:
            print(f"the {package} is not installed")
        
    if torch.cuda.is_available():
        print(f"CUDA available - GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available - using CPU")
        
if __name__ == "__main__":
    test_import()