from __future__ import annotations

from typing import NamedTuple, Protocol, Self

from tqdm import tqdm
import gymnasium as gym
import numpy as np
import numpy.typing as npt

from metaworld.env_dict import ALL_V3_ENVIRONMENTS


class Agent(Protocol):
    def eval_action(
        self, observations: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]: ...

    def reset(self, env_mask: npt.NDArray[np.bool_]) -> None: ...


class MetaLearningAgent(Agent, Protocol):
    def init(self) -> None: ...

    def adapt_action(
        self, observations: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray]]: ...

    def step(self, timestep: Timestep) -> None: ...

    def adapt(self) -> None: ...


def _get_task_names(
    envs: gym.vector.SyncVectorEnv | gym.vector.AsyncVectorEnv,
) -> list[str]:
    metaworld_cls_to_task_name = {v.__name__: k for k, v in ALL_V3_ENVIRONMENTS.items()}
    return [
        metaworld_cls_to_task_name[task_name]
        for task_name in envs.get_attr("task_name")
    ]


def evaluation(
    agent: Agent,
    eval_envs: gym.vector.SyncVectorEnv | gym.vector.AsyncVectorEnv,
    num_episodes: int = 50,
    render: bool = False,
) -> tuple[
    float,
    float,
    dict[str, float],
    dict[str, list[float]],
    dict[int, list[list[npt.NDArray[np.uint8]]]] | None,
]:
    terminate_on_success = np.all(eval_envs.get_attr("terminate_on_success")).item()
    eval_envs.call("toggle_terminate_on_success", True)

    obs: npt.NDArray[np.float64]
    obs, _ = eval_envs.reset()
    agent.reset(np.ones(eval_envs.num_envs, dtype=np.bool_))

    task_names = _get_task_names(eval_envs)
    successes = {task_name: 0 for task_name in set(task_names)}
    episodic_returns: dict[str, list[float]] = {
        task_name: [] for task_name in set(task_names)
    }

    def eval_done(returns):
        return all(len(r) >= num_episodes for _, r in returns.items())

    current_episode_frames: dict[int, list[npt.NDArray[np.uint8]]] = {
        i: [] for i in range(eval_envs.num_envs)
    }
    completed_videos: dict[int, list[list[npt.NDArray[np.uint8]]]] = {
        i: [] for i in range(eval_envs.num_envs)
    }

    while not eval_done(episodic_returns):
        if render:
            frames: list[npt.NDArray[np.uint8]] = eval_envs.call("render")
            for i, frame in enumerate(frames):
                current_episode_frames[i].append(frame)

        actions = agent.eval_action(obs)
        obs, _, terminations, truncations, infos = eval_envs.step(actions)

        dones = np.logical_or(terminations, truncations)
        agent.reset(dones)

        for i, env_ended in enumerate(dones):
            if env_ended:
                episodic_returns[task_names[i]].append(
                    float(infos["final_info"]["episode"]["r"][i])
                )
                if len(episodic_returns[task_names[i]]) <= num_episodes:
                    successes[task_names[i]] += int(infos["final_info"]["success"][i])
                    if render:
                        completed_videos[i].append(current_episode_frames[i])
                        current_episode_frames[i] = []

    episodic_returns = {
        task_name: returns[:num_episodes]
        for task_name, returns in episodic_returns.items()
    }

    success_rate_per_task = {
        task_name: task_successes / num_episodes
        for task_name, task_successes in successes.items()
    }
    mean_success_rate = np.mean(list(success_rate_per_task.values()))
    mean_returns = np.mean(list(episodic_returns.values()))

    eval_envs.call("toggle_terminate_on_success", terminate_on_success)

    return (
        float(mean_success_rate),
        float(mean_returns),
        success_rate_per_task,
        episodic_returns,
        completed_videos if render else None,
    )


def metalearning_evaluation(
    agent: MetaLearningAgent,
    eval_envs: gym.vector.SyncVectorEnv | gym.vector.AsyncVectorEnv,
    num_evals: int = 10,  # Assuming 40 goals per test task and meta batch size of 20
    adaptation_steps: int = 1,
    adaptation_episodes: int = 10,
    evaluation_episodes: int = 3,
    render: bool = False,
) -> tuple[
    float,
    float,
    dict[str, float],
    list[dict[int, list[list[npt.NDArray[np.uint8]]]]] | None,
    list[dict[int, dict[str, list[list[npt.NDArray[np.uint8]] | list[list[float]]]]]] | None,
]:
    eval_envs.call("toggle_sample_tasks_on_reset", False)
    eval_envs.call("toggle_terminate_on_success", False)
    task_names = _get_task_names(eval_envs)

    total_mean_success_rate = 0.0
    total_mean_return = 0.0
    success_rate_per_task = np.zeros((num_evals, len(set(task_names))))
    all_videos: list[dict[int, list[list[npt.NDArray[np.uint8]]]]] = []
    
    # Structure: per eval_batch -> per env -> "frames" / "rewards" -> list of episodes -> list of frames/scalars
    all_adaptation_data: list[dict[int, dict[str, Any]]] = []

    for i in range(num_evals):
        obs: npt.NDArray[np.float64]

        eval_envs.call("sample_tasks")
        agent.init()

        adaptation_data = {
            env_idx: {"frames": [], "rewards": []} 
            for env_idx in range(eval_envs.num_envs)
        }
        
        current_episode_frames = {env_idx: [] for env_idx in range(eval_envs.num_envs)}
        current_episode_rewards = {env_idx: [] for env_idx in range(eval_envs.num_envs)}

        for _ in range(adaptation_steps):
            obs, _ = eval_envs.reset()
            episodes_elapsed = np.zeros((eval_envs.num_envs,), dtype=np.uint16)

            pbar = tqdm()
            while not (episodes_elapsed >= adaptation_episodes).all():
                if render:
                    frames: list[npt.NDArray[np.uint8]] = eval_envs.call("render")
                    for env_idx, frame in enumerate(frames):
                        if episodes_elapsed[env_idx] < adaptation_episodes:
                            current_episode_frames[env_idx].append(frame)

                actions, aux_policy_outs = agent.adapt_action(obs)
                next_obs, rewards, terminations, truncations, _ = eval_envs.step(
                    actions
                )
                
                # Store rewards
                for env_idx in range(eval_envs.num_envs):
                    if episodes_elapsed[env_idx] < adaptation_episodes:
                         current_episode_rewards[env_idx].append(rewards[env_idx])

                agent.step(
                    Timestep(
                        obs,
                        actions,
                        rewards,
                        terminations,
                        truncations,
                        aux_policy_outs,
                    )
                )
                
                new_dones = np.logical_or(terminations, truncations)
                for env_idx, done in enumerate(new_dones):
                    if done and episodes_elapsed[env_idx] < adaptation_episodes:
                        if render:
                            adaptation_data[env_idx]["frames"].append(current_episode_frames[env_idx])
                            current_episode_frames[env_idx] = []
                        
                        adaptation_data[env_idx]["rewards"].append(current_episode_rewards[env_idx])
                        current_episode_rewards[env_idx] = []

                episodes_elapsed += new_dones
                obs = next_obs
                pbar.update(1)
            
            pbar.close()
            agent.adapt()

        if render:
            all_adaptation_data.append(adaptation_data)

        # Evaluation
        mean_success_rate, mean_return, _success_rate_per_task, _, videos = evaluation(
            agent, eval_envs, evaluation_episodes, render=render
        )
        if render and videos is not None:
            all_videos.append(videos)

        total_mean_success_rate += mean_success_rate
        total_mean_return += mean_return
        success_rate_per_task[i] = np.array(list(_success_rate_per_task.values()))

    success_rates = (success_rate_per_task).mean(axis=0)
    task_success_rates = {
        task_name: success_rates[i] for i, task_name in enumerate(set(task_names))
    }

    return (
        total_mean_success_rate / num_evals,
        total_mean_return / num_evals,
        task_success_rates,
        all_videos if render else None,
        all_adaptation_data if render else None,
    )


class Timestep(NamedTuple):
    observation: npt.NDArray
    action: npt.NDArray
    reward: npt.NDArray
    terminated: npt.NDArray
    truncated: npt.NDArray
    aux_policy_outputs: dict[str, npt.NDArray]
