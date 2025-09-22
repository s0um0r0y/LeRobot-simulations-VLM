# Installation and Setup Guide

## Prerequisites

### System Requirements
- **Python**: 3.8+ (recommended 3.10+)
- **Operating System**: Linux (Ubuntu 20.04+), macOS, or Windows with WSL2
- **GPU**: NVIDIA GPU with CUDA support (recommended for VLA models)
- **RAM**: 16GB+ (32GB+ recommended for large VLA models)
- **Storage**: 50GB+ free space for models and data

### Hardware Setup (Optional - for real robots)
- **Robot**: Compatible robot arm (ALOHA, Franka, UR5, etc.)
- **Cameras**: RGB cameras for visual input
- **Controllers**: Motor controllers (Dynamixel, etc.)

## Installation Steps

### 1. Create Virtual Environment
```bash
# Create conda environment
conda create -n vlm-vla-system python=3.10
conda activate vlm-vla-system

# Or use venv
python -m venv vlm-vla-env
source vlm-vla-env/bin/activate  # Linux/Mac
# vlm-vla-env\Scripts\activate  # Windows
```

### 2. Install Core Dependencies
```bash
# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install LangChain and LangGraph
pip install langchain>=0.3.0
pip install langgraph>=0.2.0
pip install langchain-anthropic  # or langchain-openai

# Install transformers for VLA models
pip install transformers>=4.40.0
pip install accelerate
pip install flash-attn  # Optional, for faster inference

# Install computer vision libraries
pip install opencv-python
pip install pillow
pip install numpy
```

### 3. Install LeRobot
```bash
# Clone LeRobot repository
git clone https://github.com/huggingface/lerobot.git
cd lerobot

# Install LeRobot
pip install -e .

# Install additional dependencies for simulation
pip install gymnasium
pip install pybullet
pip install mujoco  # Optional, for advanced physics
```

### 4. Install VLA Model Dependencies
```bash
# For OpenVLA
pip install -r https://raw.githubusercontent.com/openvla/openvla/main/requirements-min.txt

# Or for other VLA models
pip install huggingface_hub
pip install tokenizers
pip install timm
```

### 5. Install Memory Backend Dependencies
```bash
# SQLite (usually pre-installed with Python)
# For PostgreSQL backend (optional)
pip install psycopg2-binary

# For Redis backend (optional)
pip install redis
```

### 6. Set Environment Variables
```bash
# Create .env file
cat > .env << EOL
# API Keys (choose your preferred LLM provider)
ANTHROPIC_API_KEY=your_anthropic_key_here
OPENAI_API_KEY=your_openai_key_here

# Model settings
VLA_MODEL_PATH=openvla/openvla-7b
VLM_MODEL=anthropic:claude-3-5-haiku-latest

# Hardware settings  
CUDA_VISIBLE_DEVICES=0
EOL
```

## Quick Start

### 1. Test Basic Setup
```python
# test_setup.py
import sys
import importlib

def test_imports():
    """Test if all required packages are installed"""
    packages = [
        'torch', 'transformers', 'langchain', 'langgraph',
        'PIL', 'cv2', 'numpy'
    ]
    
    for package in packages:
        try:
            importlib.import_module(package)
            print(f"✅ {package} - OK")
        except ImportError:
            print(f"❌ {package} - Missing")
    
    # Test CUDA availability
    import torch
    if torch.cuda.is_available():
        print(f"✅ CUDA available - GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  CUDA not available - using CPU")

if __name__ == "__main__":
    test_imports()
```

### 2. Download and Test VLA Model
```python
# test_vla_model.py
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import torch

def test_vla_model():
    """Test VLA model loading and inference"""
    model_name = "openvla/openvla-7b"
    
    try:
        # Load processor
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        print("✅ VLA processor loaded")
        
        # Load model (this will download ~14GB)
        model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto"
        )
        print("✅ VLA model loaded")
        
        # Test inference with dummy data
        dummy_image = Image.new('RGB', (640, 480), color='red')
        prompt = "In: What action should the robot take to pick up the red block?\\nOut:"
        
        inputs = processor(prompt, dummy_image)
        print("✅ VLA model test successful")
        
    except Exception as e:
        print(f"❌ VLA model test failed: {e}")

if __name__ == "__main__":
    test_vla_model()
```

### 3. Initialize LeRobot Environment
```bash
# Test LeRobot installation
python -c "import lerobot; print('LeRobot installed successfully')"

# Download a sample dataset for testing
python -m lerobot.common.datasets.download_dataset \
    --dataset-id lerobot/aloha_static_battery \
    --data-dir ./data
```

### 4. Run the Integrated System
```python
# test_integrated_system.py
import asyncio
from integrated_vlm_vla_system import IntegratedSystem, SystemConfig

async def test_system():
    """Test the complete integrated system"""
    
    config = SystemConfig(
        vlm_model="anthropic:claude-3-5-haiku-latest",
        memory_db_path="./test_memory.sqlite",
        debug_mode=True
    )
    
    system = IntegratedSystem(config)
    
    # Test basic instruction processing
    result = await system.process_instruction(
        "Pick up the red block and place it on the table"
    )
    
    if result["success"]:
        print("✅ System test successful!")
        print(f"Generated actions: {result['generated_actions']}")
    else:
        print(f"❌ System test failed: {result.get('error')}")

if __name__ == "__main__":
    asyncio.run(test_system())
```

## Configuration Options

### VLM Configuration
```python
# config/vlm_config.py
VLM_OPTIONS = {
    "anthropic": "anthropic:claude-3-5-haiku-latest",
    "openai": "gpt-4o-mini", 
    "local": "path/to/local/model"
}
```

### VLA Model Options
```python
# config/vla_config.py  
VLA_MODELS = {
    "openvla-7b": "openvla/openvla-7b",
    "pi0": "physical-intelligence/pi0",
    "smolvla": "lerobot/smolvla_base",
    "custom": "path/to/your/model"
}
```

### Memory Backend Configuration
```python
# config/memory_config.py
MEMORY_BACKENDS = {
    "sqlite": "sqlite:///memory/checkpoints.sqlite",
    "postgresql": "postgresql://user:pass@localhost/robotics", 
    "redis": "redis://localhost:6379/0"
}
```

## Development Workflow

### 1. Development Mode Setup
```bash
# Enable development mode
export DEBUG=1
export LOG_LEVEL=DEBUG

# Use smaller models for faster iteration
export VLA_MODEL=lerobot/smolvla_base
export VLM_MODEL=anthropic:claude-3-5-haiku-latest
```

### 2. Testing Pipeline
```bash
# Run all tests
python -m pytest tests/

# Test individual components
python test_vlm_layer.py
python test_vla_layer.py  
python test_memory_system.py
python test_lerobot_interface.py
```

### 3. Data Collection
```bash
# Record demonstration data
python collect_demonstrations.py \
    --robot aloha \
    --task pick_and_place \
    --episodes 100
```

### 4. Model Training/Fine-tuning
```bash
# Fine-tune VLA model on custom data
python fine_tune_vla.py \
    --base-model openvla/openvla-7b \
    --data-dir ./data/custom_tasks \
    --output-dir ./models/fine_tuned
```

## Deployment Options

### 1. Local Development
- Use mock simulation for rapid prototyping
- SQLite memory backend
- CPU-only inference for small models

### 2. Research Setup  
- GPU-accelerated VLA inference
- PostgreSQL memory backend
- Full LeRobot simulation environment

### 3. Production Deployment
- Distributed system with separate VLM/VLA services
- Redis memory backend with clustering
- Real robot integration with safety systems

## Troubleshooting

### Common Issues

#### CUDA/GPU Issues
```bash
# Check CUDA installation
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with correct CUDA version
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Memory Issues
```bash
# Reduce model size or use quantization
export VLA_MODEL=lerobot/smolvla_base  # Smaller model
export TORCH_DTYPE=float16  # Reduce precision
```

#### Import Errors
```bash
# Install missing dependencies
pip install -r requirements.txt

# Check Python path
python -c "import sys; print(sys.path)"
```

### Performance Optimization

#### Model Loading
- Use model quantization: `load_in_8bit=True`
- Enable flash attention: `attn_implementation="flash_attention_2"`
- Use model sharding for large models

#### Memory Management
- Implement conversation truncation
- Use batch processing for multiple requests
- Configure appropriate timeout values

#### Inference Speed
- Enable torch.compile() for PyTorch 2.0+
- Use TensorRT for NVIDIA GPUs
- Implement model caching strategies

## Next Steps

1. **Run the test scripts** to verify installation
2. **Explore the example notebooks** in `examples/`
3. **Customize the configuration** for your specific use case
4. **Integrate with your robot hardware** (if available)
5. **Develop custom tasks** and collect training data
6. **Fine-tune models** on your specific domain

## Support Resources

- **Documentation**: See `docs/` directory
- **Examples**: Check `examples/` for tutorials
- **Community**: Join robotics and AI forums
- **Issues**: Report bugs on GitHub repositories

For questions or support, refer to the individual project documentation:
- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LeRobot Documentation](https://huggingface.co/docs/lerobot)
- [OpenVLA Documentation](https://openvla.github.io/)