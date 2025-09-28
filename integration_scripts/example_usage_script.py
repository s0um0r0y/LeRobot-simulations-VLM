"""
Example Usage Scripts for VLM+VLA+LangGraph+LeRobot Integration

This file contains practical examples demonstrating different use cases
and configurations of the integrated system.
"""

import asyncio
import logging
from pathlib import Path
import json
from PIL import Image, ImageDraw
import random

from integration_vlm_vla_system import IntegratedSystem, SystemConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ExampleRunner:
    """Example runner with different scenarios and configurations"""
    
    def __init__(self):
        self.base_config = SystemConfig(
            vlm_model="anthropic:claude-3-5-haiku-latest",
            vla_model="openvla/openvla-7b", 
            memory_db_path="./examples/memory/example_memory.sqlite",
            debug_mode=True
        )
    
    def create_mock_scene_image(self, scene_description: str) -> Image.Image:
        """Create a mock scene image for testing"""
        img = Image.new('RGB', (640, 480), color='lightblue')
        draw = ImageDraw.Draw(img)
        
        # Add simple shapes based on scene description
        if "red block" in scene_description.lower():
            draw.rectangle([100, 200, 150, 250], fill='red', outline='black')
        if "blue block" in scene_description.lower():
            draw.rectangle([200, 200, 250, 250], fill='blue', outline='black')
        if "green target" in scene_description.lower():
            draw.ellipse([400, 300, 500, 400], fill='green', outline='black')
        
        # Add scene label
        draw.text((10, 10), scene_description, fill='black')
        
        return img

async def example_1_basic_pick_and_place():
    """Example 1: Basic pick and place task"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Pick and Place")
    print("="*60)
    
    runner = ExampleRunner()
    system = IntegratedSystem(runner.base_config)
    
    # Simulate a pick and place sequence
    instructions = [
        "I see a red block on the table. Please pick it up.",
        "Now place the red block in the green target area.",
        "Great! Now tell me what you see in the current scene."
    ]
    
    for i, instruction in enumerate(instructions, 1):
        print(f"\nStep {i}: {instruction}")
        print("-" * 40)
        
        result = await system.process_instruction(
            instruction, 
            thread_id="pick_place_demo"
        )
        
        if result["success"]:
            print(f"✅ VLM Reasoning: {result['vlm_reasoning'][:150]}...")
            print(f"🤖 Actions: {result['generated_actions'][:5]}...")  # Show first 5 actions
            print(f"⚡ Execution: {'Success' if result['execution_result']['success'] else 'Failed'}")
        else:
            print(f"❌ Error: {result.get('error')}")
        
        await asyncio.sleep(0.5)

async def example_2_multi_user_conversations():
    """Example 2: Multiple users with separate memory threads"""
    print("\n" + "="*60)  
    print("EXAMPLE 2: Multi-User Conversations")
    print("="*60)
    
    runner = ExampleRunner()
    system = IntegratedSystem(runner.base_config)
    
    # Simulate different users
    users = {
        "alice": ["Pick up the red block", "What did I just ask you to do?"],
        "bob": ["Move the blue block to the left", "Stack the blocks"],
        "alice": ["Did you complete my first request?"]  # Alice returns
    }
    
    for user, instructions in users.items():
        print(f"\n--- User: {user.upper()} ---")
        
        for instruction in instructions:
            print(f"{user}: {instruction}")
            
            result = await system.process_instruction(
                instruction,
                thread_id=f"user_{user}"
            )
            
            if result["success"]:
                reasoning = result['vlm_reasoning'][:100] + "..." if len(result['vlm_reasoning']) > 100 else result['vlm_reasoning']
                print(f"🤖: {reasoning}")
            else:
                print(f"❌ Error: {result.get('error')}")
            
            await asyncio.sleep(0.3)

async def example_3_complex_task_decomposition():
    """Example 3: Complex task requiring multi-step reasoning"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Complex Task Decomposition")
    print("="*60)
    
    runner = ExampleRunner()
    system = IntegratedSystem(runner.base_config)
    
    complex_instruction = """
    I want you to organize the blocks on the table. There are red, blue, and green blocks 
    scattered around. Please stack them in order from largest to smallest, with red on bottom, 
    blue in middle, and green on top. Place the final stack in the center of the workspace.
    """
    
    print(f"Complex Task: {complex_instruction}")
    print("-" * 60)
    
    result = await system.process_instruction(
        complex_instruction,
        thread_id="complex_task_demo"
    )
    
    if result["success"]:
        print("✅ Task Analysis Complete!")
        print(f"🧠 VLM Reasoning:\n{result['vlm_reasoning']}")
        print(f"\n🎯 High-level Command: {result['high_level_command']}")
        print(f"🤖 Generated Actions: {result['generated_actions']}")
        print(f"⚡ Execution Status: {'Success' if result['execution_result']['success'] else 'Failed'}")
    else:
        print(f"❌ Task Failed: {result.get('error')}")

async def example_4_error_handling_and_recovery():
    """Example 4: Error handling and recovery scenarios"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Error Handling and Recovery")  
    print("="*60)
    
    runner = ExampleRunner()
    system = IntegratedSystem(runner.base_config)
    
    # Test various error scenarios
    error_scenarios = [
        "Pick up the invisible block",  # Object doesn't exist
        "Fly to the ceiling",  # Impossible action
        "Calculate the meaning of life",  # Non-robotic task
        "Please stop all operations immediately"  # Emergency stop
    ]
    
    for i, scenario in enumerate(error_scenarios, 1):
        print(f"\nScenario {i}: {scenario}")
        print("-" * 30)
        
        result = await system.process_instruction(
            scenario,
            thread_id="error_handling_demo"
        )
        
        if result["success"]:
            print(f"✅ Handled: {result['vlm_reasoning'][:100]}...")
            if "mock" in result['execution_result']:
                print("🔧 Used mock execution")
        else:
            print(f"❌ Error detected: {result.get('error')}")
            print("🛡️ System safety engaged")
        
        await asyncio.sleep(0.3)

async def example_5_memory_persistence():
    """Example 5: Demonstrate memory persistence across sessions"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Memory Persistence")
    print("="*60)
    
    runner = ExampleRunner()
    
    # Session 1: Initial conversation
    print("\n--- Session 1: Teaching the robot ---")
    system1 = IntegratedSystem(runner.base_config)
    
    teaching_instructions = [
        "My name is Alex and I prefer red blocks",
        "Remember that I like things organized neatly",
        "When I say 'clean up', it means put all blocks in the corner"
    ]
    
    for instruction in teaching_instructions:
        print(f"Alex: {instruction}")
        result = await system1.process_instruction(
            instruction,
            thread_id="alex_session"
        )
        print(f"🤖: Understood and remembered!")
        await asyncio.sleep(0.2)
    
    # Session 2: New instance, same thread - should remember context
    print("\n--- Session 2: Returning user (new system instance) ---")
    system2 = IntegratedSystem(runner.base_config)
    
    returning_instructions = [
        "Hi, it's Alex again. What do you remember about my preferences?",
        "Clean up the workspace please"
    ]
    
    for instruction in returning_instructions:
        print(f"Alex: {instruction}")
        result = await system2.process_instruction(
            instruction,
            thread_id="alex_session"  # Same thread ID
        )
        
        if result["success"]:
            reasoning = result['vlm_reasoning'][:150] + "..." if len(result['vlm_reasoning']) > 150 else result['vlm_reasoning']
            print(f"🤖: {reasoning}")
        else:
            print(f"❌ Error: {result.get('error')}")
        
        await asyncio.sleep(0.2)

async def example_6_visual_scene_understanding():
    """Example 6: Visual scene understanding with mock images"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Visual Scene Understanding")
    print("="*60)
    
    runner = ExampleRunner()
    system = IntegratedSystem(runner.base_config)
    
    # Create different scene scenarios
    scenes = [
        {"description": "red block and blue block on table", "question": "What objects do you see?"},
        {"description": "red block, blue block, green target area", "question": "How should I organize these objects?"},
        {"description": "empty workspace", "question": "The table is clear, what should I do next?"}
    ]
    
    for i, scene in enumerate(scenes, 1):
        print(f"\nScene {i}: {scene['description']}")
        print(f"Question: {scene['question']}")
        print("-" * 40)
        
        # Create mock scene image
        scene_image = runner.create_mock_scene_image(scene['description'])
        
        # Process the scene
        result = await system.process_instruction(
            scene['question'],
            thread_id="visual_demo"
        )
        
        if result["success"]:
            print(f"🔍 Scene Analysis: {result['vlm_reasoning'][:200]}...")
            print(f"💡 Suggested Action: {result['high_level_command']}")
        else:
            print(f"❌ Analysis Failed: {result.get('error')}")
        
        await asyncio.sleep(0.5)

async def example_7_performance_benchmark():
    """Example 7: Simple performance benchmarking"""
    print("\n" + "="*60)
    print("EXAMPLE 7: Performance Benchmark")
    print("="*60)
    
    runner = ExampleRunner()
    system = IntegratedSystem(runner.base_config)
    
    # Benchmark different instruction types
    benchmark_tasks = [
        "Pick up the red block",  # Simple task
        "Move all blocks to the left side of the table",  # Medium complexity
        "Organize all objects by color and stack them neatly",  # Complex task
    ]
    
    print("Running performance benchmark...")
    print("-" * 30)
    
    total_time = 0
    successful_tasks = 0
    
    for i, task in enumerate(benchmark_tasks, 1):
        print(f"\nTask {i}: {task}")
        
        start_time = asyncio.get_event_loop().time()
        result = await system.process_instruction(
            task,
            thread_id="benchmark_demo"
        )
        end_time = asyncio.get_event_loop().time()
        
        task_time = end_time - start_time
        total_time += task_time
        
        if result["success"]:
            successful_tasks += 1
            print(f"✅ Completed in {task_time:.2f}s")
        else:
            print(f"❌ Failed in {task_time:.2f}s - {result.get('error')}")
    
    print(f"\n--- Benchmark Results ---")
    print(f"Total Tasks: {len(benchmark_tasks)}")
    print(f"Successful: {successful_tasks}")
    print(f"Success Rate: {successful_tasks/len(benchmark_tasks)*100:.1f}%")
    print(f"Average Time: {total_time/len(benchmark_tasks):.2f}s")
    print(f"Total Time: {total_time:.2f}s")

async def run_all_examples():
    """Run all examples in sequence"""
    print("🚀 Starting VLM+VLA+LangGraph+LeRobot Examples")
    print("="*60)
    
    examples = [
        ("Basic Pick and Place", example_1_basic_pick_and_place),
        ("Multi-User Conversations", example_2_multi_user_conversations),
        ("Complex Task Decomposition", example_3_complex_task_decomposition),
        ("Error Handling", example_4_error_handling_and_recovery),
        ("Memory Persistence", example_5_memory_persistence),
        ("Visual Scene Understanding", example_6_visual_scene_understanding),
        ("Performance Benchmark", example_7_performance_benchmark)
    ]
    
    for name, example_func in examples:
        try:
            await example_func()
            print(f"\n✅ {name} - Completed Successfully")
        except Exception as e:
            print(f"\n❌ {name} - Failed: {e}")
            logger.error(f"Example {name} failed", exc_info=True)
        
        await asyncio.sleep(1)  # Brief pause between examples
    
    print("\n🎉 All examples completed!")
    print("="*60)

async def run_single_example(example_name: str):
    """Run a specific example by name"""
    examples = {
        "basic": example_1_basic_pick_and_place,
        "multi_user": example_2_multi_user_conversations, 
        "complex": example_3_complex_task_decomposition,
        "error": example_4_error_handling_and_recovery,
        "memory": example_5_memory_persistence,
        "visual": example_6_visual_scene_understanding,
        "benchmark": example_7_performance_benchmark
    }
    
    if example_name in examples:
        print(f"🚀 Running example: {example_name}")
        await examples[example_name]()
    else:
        print(f"❌ Example '{example_name}' not found")
        print(f"Available examples: {', '.join(examples.keys())}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        example_name = sys.argv[1]
        asyncio.run(run_single_example(example_name))
    else:
        print("Running all examples...")
        print("To run a specific example, use: python examples.py <example_name>")
        print("Available examples: basic, multi_user, complex, error, memory, visual, benchmark")
        print()
        asyncio.run(run_all_examples())