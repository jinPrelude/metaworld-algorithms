from metaworld_algorithms.envs import MetaworldMetaLearningConfig
import gymnasium as gym
import numpy as np

def check_task_distribution():
    config = MetaworldMetaLearningConfig(
        env_id="ML10",
        meta_batch_size=20,
        total_goals_per_task_test=40,
    )
    
    print("Spawning test environments...")
    envs = config.spawn_test(seed=1)
    
    task_names = envs.get_attr("task_name")
    print(f"Task names in vector (size {len(task_names)}):")
    from collections import Counter
    counts = Counter(task_names)
    for name, count in counts.items():
        print(f"  {name}: {count}")
    
    print("\nCalling sample_tasks and checking again...")
    envs.call("sample_tasks")
    task_names_after = envs.get_attr("task_name")
    counts_after = Counter(task_names_after)
    for name, count in counts_after.items():
        print(f"  {name}: {count}")
    
    envs.close()

if __name__ == "__main__":
    check_task_distribution()
