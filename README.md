# metaworld-algorithms
Implementations of Multi-Task and Meta-Learning baselines for the Metaworld benchmark

## Installation

### From a clone of the repository

1. Install [uv](https://docs.astral.sh/uv/)
2. Create a virtual environment for the project (with Python>=3.12)
   ```
   uv venv .venv --python 3.12
   ```
3. Activate the virtual environment
   ```
   source .venv/bin/activate
   ```
4. Install the dependencies
   ```
   uv pip install -e ".[cuda12]" --python .venv/bin/python
   ```

### Troubleshooting (editable install)

If `uv pip install -e ...` fails with errors like:
- `ValueError: No distribution was found ...`
- `OSError: [Errno 39] Directory not empty: ~/.cache/uv/builds-v0/...`

Try the following, in order:

1. Remove local build artifacts:
   ```
   rm -rf build/ *.egg-info/
   ```
2. Clear uv's cache:
   ```
   uv cache clean
   ```
3. On HPC (often NFS home dirs), move uv's cache to node-local storage and retry:
   ```
   export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-$USER"
   mkdir -p "$UV_CACHE_DIR"
   uv pip install -e ".[cuda12]" --python .venv/bin/python
   ```
   (Alternatively, add `--no-cache` for a one-off install.)

### On HPC

On HPC systems, the combination of login/compute nodes, `module load cuda/...`, and `conda (base)` can cause your **Python interpreter** or **CUDA dynamic library paths** to get mixed, which can break installation or GPU detection. The two steps below make the setup much more robust.


1. **If JAX CUDA fails, prepend the venv’s `nvjitlink` directory to `LD_LIBRARY_PATH`**
   - JAX’s CUDA plugin loads CUDA components at runtime (e.g., cuSPARSE). On HPC, system/module CUDA libraries and the NVIDIA CUDA libraries installed in your `.venv` can get **mixed**, which may cause symbol/version conflicts and make JAX fall back to CPU.
   - Prepending this path makes the dynamic linker prefer the `libnvJitLink.so.12` shipped in your `.venv`:
     ```
     export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH"
     ```
   - Quick check:
     ```
     python -c "import jax; print(jax.devices())"
     ```

> [!Important]
> Installing this package with no extras specified, i.e. `uv pip install -e .` **will not work**.
> You need to be explicit about your choice of accelerator by specifying the correct extra when installing.

> [!NOTE]
> The command in step 3. will install with NVIDIA GPU support. To use other accelerators, replace `cuda12` with the appropriate accelerator name.
> Valid options are:
> - `cpu` (No accelerator)
> - `tpu` (GCP TPUs)
> - `cuda12` (NVIDIA GPUs)
> - `metal` (Apple Silicon)
>
> For example, to install with TPU support, the proper commmand would be
> ```
> uv pip install -e ".[tpu]"
> ```


## Structure

Here is how you can navigate this repository:

- `examples` contains code for running baselines.
- `metaworld_algorithms/rl/algorithms` contains the implementations of baseline *algorithms* (e.g. MTSAC, MTPPO, MAML, etc).
- `metaworld_algorithms/nn` contains the implementations of *neural network architectures* used in multi-task RL (e.g. Soft-Modules, PaCo, MOORE, etc).
- `metaworld_algorithms/rl/networks.py` contains code that wraps these neural network building blocks into agent components (actor networks, critic networks, etc).
- `metaworld_algorithms/rl/buffers.py` contains code for the buffers used.
- `metaworld_algorithms/rl/algorithms/base.py` contains code for training loops (e.g. on-policy, off-policy, meta-rl).
- `meatworld_algorithms/envsmetaworld.py` contains utilities for wrapping metaworld for use with these baselines.
