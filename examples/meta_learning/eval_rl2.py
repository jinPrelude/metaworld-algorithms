import pathlib
from dataclasses import dataclass

from tqdm import tqdm
import imageio
import gymnasium as gym
import numpy as np
import tyro
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas



from metaworld_algorithms.checkpoint import load_agent_checkpoint
from metaworld_algorithms.config.networks import (
    RecurrentContinuousActionPolicyConfig,
)
from metaworld_algorithms.config.nn import (
    RecurrentNeuralNetworkConfig,
    VanillaNetworkConfig,
)
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.utils import Activation, CellType, Initializer, StdType
from metaworld_algorithms.envs import MetaworldMetaLearningConfig
from metaworld_algorithms.rl.algorithms import RL2Config, RL2

from metaworld_algorithms.custom_evaluation import metalearning_evaluation

@dataclass(frozen=True)
class Args:
    checkpoint_dir: pathlib.Path
    checkpoint_step: int | None = None
    env_id: str = "ML10"
    video_dir: pathlib.Path = pathlib.Path("videos")
    seed: int = 1
    num_eval_episodes: int = 3
    num_adaptation_episodes: int = 10
    render: bool = True



def _create_composite_frames(
    frames_list: list[list[np.ndarray]],
    rewards_list: list[list[float]],
) -> list[np.ndarray]:
    """
    Creates composite frames with the environment rendering at the top
    and a cumulative reward plot at the bottom.
    """
    if not frames_list:
        return []

    # Flatten frames
    all_frames = [frame for episode in frames_list for frame in episode]
    if not all_frames:
        return []

    # Prepare full reward trace (cumulative per episode)
    full_reward_trace = []
    # episode_boundaries = [0]
    # total_steps = 0
    
    for r_episode in rewards_list:
        acc_r = np.cumsum(r_episode)
        full_reward_trace.extend(acc_r)
        # total_steps += len(r_episode)
        # episode_boundaries.append(total_steps)

    composite_frames = []
    
    # Plot Setup
    fig, ax = plt.subplots(figsize=(6, 2), dpi=100)
    canvas = FigureCanvas(fig)
    
    # Pre-calculate global min/max for stable Y-axis
    y_min = min(full_reward_trace) if full_reward_trace else 0
    y_max = max(full_reward_trace) if full_reward_trace else 1
    y_margin = (y_max - y_min) * 0.1 if full_reward_trace else 1.0
    ax.set_ylim(y_min - y_margin, y_max + y_margin)
    ax.set_xlim(0, len(full_reward_trace))
    
    ax.plot(range(len(full_reward_trace)), full_reward_trace, color='blue', linewidth=1)
    ax.set_ylabel('Acc. Return')
    ax.set_xlabel('Total Timesteps')
    ax.grid(True, alpha=0.3)
    
    from PIL import Image

    # Iterate frames
    for current_step, frame in enumerate(all_frames):
        if current_step >= len(full_reward_trace):
            break
        
        # Add moving point
        point_scat = ax.scatter([current_step], [full_reward_trace[current_step]], color='red', s=30, zorder=5)
        
        # Render plot
        canvas.draw()
        
        # Use tostring_argb() as tostring_rgb() is deprecated
        plot_rgba = np.frombuffer(canvas.tostring_argb(), dtype='uint8')
        plot_rgba = plot_rgba.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        # Convert ARGB to RGB (buffer is ARGB, but usually numpy sees it as BGRA or something depending on system? 
        # CAUTION: tostring_argb() returns (A, R, G, B). 
        # But earlier I used [..., 1:] which drops A, giving (R, G, B).Correct.
        plot_image = plot_rgba[..., 1:]
        
        # Resize Plot to match Frame Width
        frame_h, frame_w, _ = frame.shape
        plot_h, plot_w, _ = plot_image.shape
        
        scale = frame_w / plot_w
        new_plot_h = int(plot_h * scale)
        
        # Use PIL for resizing
        img = Image.fromarray(plot_image)
        img = img.resize((frame_w, new_plot_h), Image.Resampling.LANCZOS)
        plot_resized = np.array(img)

        # Concatenate
        composite_frame = np.concatenate([frame, plot_resized], axis=0) # Stack vertically
        composite_frames.append(composite_frame)
        
        # Cleanup point for next iter
        point_scat.remove()

    plt.close(fig)
    return composite_frames


def save_adaptation_videos(
    all_adaptation_data: list[dict],
    video_dir: pathlib.Path,
    num_evals: int,
) -> None:
    """Saves adaptation videos with attached reward plots."""
    for batch_idx, batch_data in enumerate(tqdm(all_adaptation_data, desc="Saving adaptation videos")):
        for env_idx, data in batch_data.items():
            env_dir = video_dir / f"env_{env_idx}"
            env_dir.mkdir(exist_ok=True)
            
            frames_list = data["frames"]
            rewards_list = data["rewards"]
            
            composite_frames = _create_composite_frames(frames_list, rewards_list)
            
            if composite_frames:
                filename = "adaptation.mp4" 
                if num_evals > 1:
                    filename = f"adaptation_batch_{batch_idx}.mp4"
                    
                save_path = env_dir / filename
                imageio.mimsave(save_path, composite_frames, fps=30, output_params=["-v", "quiet"])


def save_evaluation_videos(
    all_videos: list[dict],
    video_dir: pathlib.Path,
    num_envs: int,
) -> None:
    """Saves standard evaluation videos."""
    global_episode_counters = {env_idx: 0 for env_idx in range(num_envs)}
    
    for batch_videos in tqdm(all_videos, desc="Saving evaluation videos"):
        for env_idx, episodes in batch_videos.items():
            env_dir = video_dir / f"env_{env_idx}"
            env_dir.mkdir(exist_ok=True)
            
            for episode_frames in episodes:
                iter_num = global_episode_counters[env_idx]
                save_path = env_dir / f"iter_{iter_num}.mp4"
                
                imageio.mimsave(save_path, episode_frames, fps=30, output_params=["-v", "quiet"])
                
                global_episode_counters[env_idx] += 1



def main() -> None:
    args = tyro.cli(Args)

    # Determine config based on env_id
    if args.env_id == "ML10":
        meta_batch_size = 10 # Evaluation often uses same batch size or potentially less. 
        # ML10 has 10 test tasks. 
        # But we can set meta_batch_size to anything supported by the model if strictly on-policy?
        # RL2 uses meta_batch_size in config to define architecture? No, usually just for training batching.
        # However, RL2 algorithm config has `num_tasks=meta_batch_size`.
        # meta_batch_size = 20 # Matching training default
        # total_goals_test = 40 # Default
        total_goals_test = 2
    elif args.env_id == "ML45":
        meta_batch_size = 20
        total_goals_test = 4
    else:
        raise ValueError(f"Unsupported env_id: {args.env_id}")

    # Reconstruct Environment Config
    # We use a dummy meta_batch_size for env config if we just want to spawn one test env for video?
    # But for quantitative eval we want the full batch.
    
    env_config = MetaworldMetaLearningConfig(
        env_id=args.env_id,
        meta_batch_size=meta_batch_size,
        total_goals_per_task_test=total_goals_test,
        recurrent_info_in_obs=True,
        evaluation_num_episodes=args.num_eval_episodes,
        evaluation_adaptation_episodes=args.num_adaptation_episodes,
    )

    # Reconstruct Algorithm Config (MUST match training)
    alg_config = RL2Config(
        num_tasks=meta_batch_size,
        meta_batch_size=meta_batch_size,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        policy_config=RecurrentContinuousActionPolicyConfig(
            encoder_config=VanillaNetworkConfig(
                width=256,
                depth=2,
                kernel_init=Initializer.XAVIER_UNIFORM,
                bias_init=Initializer.ZEROS,
                activation=Activation.Tanh,
            ),
            network_config=RecurrentNeuralNetworkConfig(
                width=256,
                cell_type=CellType.GRU,
                activation=Activation.Tanh,
                recurrent_kernel_init=Initializer.ORTHOGONAL,
                kernel_init=Initializer.XAVIER_UNIFORM,
                bias_init=Initializer.ZEROS,
                optimizer=OptimizerConfig(lr=5e-4, max_grad_norm=1.0),
            ),
            log_std_min=np.log(1e-6),
            log_std_max=None,
            std_type=StdType.MLP_HEAD,
            squash_tanh=False,
            head_kernel_init=Initializer.XAVIER_UNIFORM,
            head_bias_init=Initializer.ZEROS,
            activate_head=True,
        ),
        num_epochs=10,
        chunk_len=250,
        normalize_advantages=False,
    )

    # Initialize Environment
    print("Spawning test environments...")
    # Manual spawning to enable render_mode
    # eval_envs = env_config.spawn_test(seed=args.seed)
    kwargs = dict(
        seed=args.seed,
        terminate_on_success=True,
        vector_strategy="async",
        max_episode_steps=env_config.max_episode_steps,
        meta_batch_size=meta_batch_size,
        total_tasks_per_cls=total_goals_test,
        reward_function_version=env_config.reward_func_version,
        recurrent_info_in_obs=env_config.recurrent_info_in_obs,
        reward_normalization_method=env_config.reward_normalization_method,
        normalize_observations=env_config.normalize_observations,
    )
    if args.render:
        kwargs["render_mode"] = "rgb_array"
    
    eval_envs = gym.make_vec(
        f"Meta-World/{args.env_id}-test",
        **kwargs,
    )

    # Initialize Algorithm
    print("Initializing Agent...")
    agent = RL2.initialize(alg_config, env_config, seed=args.seed)

    # Load Checkpoint
    ckpt_path = args.checkpoint_dir / "checkpoints"
    print(f"Loading checkpoint from {ckpt_path}...")
    try:
        agent, metadata = load_agent_checkpoint(ckpt_path, agent, checkpoint_step=args.checkpoint_step)
        print(f"Loaded checkpoint from step {metadata.get('step', 'unknown')}")
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        print("Ensure the checkpoint directory exists and contains valid checkpoints.")
        return

    # 1. Quantitative Evaluation
    print("Starting Quantitative Evaluation...")
    # Wrap agent if needed (Run.py calls agent.wrap())
    # But RL2 might not need wrapping for evaluate_metalearning?
    # Run.py: env.evaluate_metalearning(eval_envs, agent.wrap())
    # Let's check RL2.wrap()
    # It seems needed.
    
    # mean_success, mean_return, success_per_task = env_config.evaluate_metalearning(
    #     eval_envs, agent.wrap()
    # )
    env_id = env_config.env_id
    if env_id == "ML10" or env_id == "ML45" or env_id == "ML25":
        num_classes = 5
    elif env_id == "ML1":
        num_classes = 1
    else:
        raise ValueError(f"Unsupported env_id: {env_id}")

    num_evals = (
        num_classes * env_config.total_goals_per_task_test
    ) // env_config.meta_batch_size
    print(f"num_evals: {num_evals}")

    mean_success, mean_return, success_per_task, all_videos, all_adaptation_data = metalearning_evaluation(
        agent.wrap(),
        eval_envs,
        evaluation_episodes=env_config.evaluation_num_episodes,
        adaptation_steps=env_config.evaluation_adaptation_steps,
        adaptation_episodes=env_config.evaluation_adaptation_episodes,
        num_evals=num_evals,
        render=args.render,
    )

    
    print("=" * 50)
    print(f"Mean Success Rate: {mean_success:.2%}")
    print(f"Mean Return: {mean_return:.2f}")
    print("Success Rate per Task:")
    for task, rate in success_per_task.items():
        print(f"  {task}: {rate:.2%}")
    print("=" * 50)

    eval_envs.close()

    # Video Saving
    if args.render:
        checkpoint_name = args.checkpoint_dir.name
        final_video_dir = args.video_dir / checkpoint_name
        print(f"Saving videos to {final_video_dir}...")
        final_video_dir.mkdir(parents=True, exist_ok=True)
        
        if all_adaptation_data:
            save_adaptation_videos(all_adaptation_data, final_video_dir, num_evals)
            
        if all_videos:
            save_evaluation_videos(all_videos, final_video_dir, eval_envs.num_envs)

    print("Done.")


if __name__ == "__main__":
    main()
