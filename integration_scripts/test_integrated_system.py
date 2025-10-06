import asyncio
from integration_vlm_vla_system import IntegratedSystem, SystemConfig

async def test_system():
    config = SystemConfig(
        vlm_model="anthropic:claude-3-5-haiku-latest",
        memory_db_path="./test_memory.sqlite",
        debug_mode=True
    )
    system = IntegratedSystem(config)
    
    result = await system.process_instruction("Pick up the red block and place it on the table")
    
    if result["success"]:
        print("System test successful!")
        print(f"Generated actions: {result['generated_actions']}")
    else:
        print(f"System test failed: {result.get('error')}")
        
if __name__ == "__main__":
    asyncio.run(test_system())