# Docker setup

Run from the repository root. The host needs Docker with NVIDIA Container
Toolkit and an Isaac Sim-compatible GPU/driver. Scene and object assets are
external and must be supplied by the user.

```bash
docker build -f source/data-collection/Dockerfile -t extdex-collection .
```

The image installs Python 3.11, CUDA 12.6, Isaac Sim 5.1, Isaac Lab, cuRobo,
and the collection/export packages. Dependency versions are pinned in the
Dockerfile and `constraints.txt`. The image opens a shell; it starts no jobs.
For configs using GraspGenX, opt in to its environment and model downloads:

```bash
docker build --build-arg INSTALL_GRASPGENX=1 \
  -f source/data-collection/Dockerfile -t extdex-collection .
```

Provide an asset root containing `scenes/`, `objects/`, `objects_new/` (catalog assets), and (for dynamic-mass
objects) `dynamic_objects/`. Use your actual absolute paths below. Review and
accept NVIDIA's Isaac Sim license before setting `ACCEPT_EULA=Y`.

```bash
docker run --rm -it --gpus all --shm-size=8g \
  -e ACCEPT_EULA=Y \
  --mount type=bind,src=/absolute/path/to/assets,dst=/assets,readonly \
  --mount type=bind,src=/absolute/path/to/output,dst=/output \
  extdex-collection
```

Inside the container, select a config and a new output directory:

```bash
python scripts/autonomous/throwing/collect.py \
  --config configs/autonomous/collection.yaml \
  --output_dir /output/uniform_dynamic_run1 --headless
```

The unified config currently uses GraspGenX for grasp poses, cuRobo for pickup
motion, and SLSQP for throw optimization. Build with `INSTALL_GRASPGENX=1` for
that config. Grasp and throw banks are disabled. Use `--object`, `--destination`,
and `--scene` to select the task without editing or duplicating YAML files.
