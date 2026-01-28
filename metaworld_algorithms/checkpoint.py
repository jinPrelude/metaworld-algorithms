# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
import pathlib
import random
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
import orbax.checkpoint as ocp

from metaworld_algorithms.rl.buffers import AbstractReplayBuffer
from metaworld_algorithms.types import (
    CheckpointMetadata,
    EnvCheckpoint,
    GymVectorEnv,
    ReplayBufferCheckpoint,
    RNGCheckpoint,
)

if TYPE_CHECKING:
    from metaworld_algorithms.rl.algorithms.base import Algorithm


class Checkpoint(TypedDict):
    agent: "Algorithm"
    buffer: NotRequired[ReplayBufferCheckpoint]
    env_states: EnvCheckpoint
    rngs: RNGCheckpoint
    metadata: CheckpointMetadata


def checkpoint_envs(envs: GymVectorEnv) -> list[tuple[str, dict]]:
    return envs.call("get_checkpoint")  # pyright: ignore [reportReturnType]


def load_env_checkpoints(envs: GymVectorEnv, env_ckpts: list[tuple[str, dict]]):
    envs.call("load_checkpoint", env_ckpts)


def get_last_agent_checkpoint_save_args(
    agent: "Algorithm", metrics: dict[str, float]
) -> ocp.args.CheckpointArgs:
    return ocp.args.Composite(
        agent=ocp.args.StandardSave(agent), metadata=ocp.args.JsonSave(metrics)
    )


def get_agent_checkpoint_restore_args(agent: "Algorithm") -> ocp.args.CheckpointArgs:
    return ocp.args.Composite(
        agent=ocp.args.StandardRestore(agent),
        metadata=ocp.args.JsonRestore(),
    )


def get_checkpoint_save_args(
    agent: "Algorithm",
    envs: GymVectorEnv,
    total_steps: int,
    episodes_ended: int,
    run_timestamp: str | None,
    buffer: AbstractReplayBuffer | None = None,
) -> ocp.args.CheckpointArgs:
    if buffer is not None:
        rb_ckpt = buffer.checkpoint()
        buffer_args = ocp.args.Composite(
            data=ocp.args.StandardSave(rb_ckpt["data"]),
            rng_state=ocp.args.JsonSave(rb_ckpt["rng_state"]),
        )
    else:
        buffer_args = None

    env_checkpoints = checkpoint_envs(envs)

    args = {
        "agent": ocp.args.StandardSave(agent),
        "env_states": ocp.args.JsonSave(env_checkpoints),
        "rngs": ocp.args.Composite(
            python_rng_state=ocp.args.StandardSave(random.getstate()),
            global_numpy_rng_state=ocp.args.NumpyRandomKeySave(np.random.get_state()),
        ),
        "metadata": ocp.args.JsonSave(
            {
                "step": total_steps,
                "episodes_ended": episodes_ended,
                "timestamp": run_timestamp,
            }
        ),
    }
    if buffer_args is not None:
        args["buffer"] = buffer_args
    return ocp.args.Composite(**args)


def get_checkpoint_restore_args(
    agent: "Algorithm", buffer: AbstractReplayBuffer | None = None
) -> ocp.args.CheckpointArgs:
    if buffer is not None:
        rb_ckpt = buffer.checkpoint()
        buffer_args = ocp.args.Composite(
            data=ocp.args.StandardRestore(rb_ckpt["data"]),
            rng_state=ocp.args.JsonRestore(),
        )
    else:
        buffer_args = None

    args = {
        "agent": ocp.args.StandardRestore(agent),
        "env_states": ocp.args.JsonRestore(),
        "rngs": ocp.args.Composite(
            python_rng_state=ocp.args.StandardRestore(random.getstate()),
            global_numpy_rng_state=ocp.args.NumpyRandomKeyRestore(),
        ),
        "metadata": ocp.args.JsonRestore(),
    }

    if buffer_args is not None:
        args["buffer"] = buffer_args
    return ocp.args.Composite(**args)


def get_metadata_only_restore_args() -> ocp.args.CheckpointArgs:
    return ocp.args.Composite(metadata=ocp.args.JsonRestore())


def load_agent_checkpoint(
    checkpoint_dir: pathlib.Path,
    agent: "Algorithm",
    step: int | None = None,
) -> tuple["Algorithm", CheckpointMetadata]:
    """
    Loads only the agent and metadata from a checkpoint.
    Useful for evaluation.
    """
    # Assuming standard items present in training
    # We only care about agent and metadata for eval
    
    # We open manager with read-only/no-create options implicitly by only providing path?
    # Actually Orbax needs to know item_names to reconstruct structure if we use CheckpointManager in the same way.
    # But we can just try to restore with the args we want.
    
    checkpoint_manager = ocp.CheckpointManager(
         checkpoint_dir.absolute(),
         # We list items that are likely there to avoid warnings, or just the ones we want?
         # Orbax's CheckpointManager is a bit strict.
         # Let's try to just open it without items and see if restore works with specific args.
         # Actually, looking at Run.py, it specifies item_names.
         item_names=("agent", "env_states", "rngs", "metadata", "buffer"),
         options=ocp.CheckpointManagerOptions(create=False)
    )
    
    restore_step = step if step is not None else checkpoint_manager.latest_step()
    if restore_step is None:
        raise ValueError(f"No checkpoints found in {checkpoint_dir}")

    # We use a custom restore args that only asks for agent and metadata
    # This assumes the checkpoint was saved with structure matching these keys.
    restore_args = ocp.args.Composite(
        agent=ocp.args.StandardRestore(agent),
        metadata=ocp.args.JsonRestore(),
    )
    
    # The restoration might complain if we don't restore everything corresponding to item_names
    # if the manager thinks they exist.
    # However, 'restore' method takes 'args' which dictates what acts as the target.
    # If other items are in the checkpoint, they should be ignored if not in args (hopefully).
    
    # Wait, orbax CheckpointManager usually returns a dictionary of items.
    # If we pass args=Composite(agent=...), it should return {'agent': ..., 'metadata': ...}
    
    ckpt = checkpoint_manager.restore(restore_step, args=restore_args)
    
    # ckpt is a dict-like object
    return ckpt["agent"], ckpt["metadata"]
