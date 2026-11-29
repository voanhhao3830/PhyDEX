#!/usr/bin/env bash
# Inference-only install alongside Isaac Lab. No changes to its environment.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
ISAAC_PYTHON=${ISAAC_PYTHON:-python}
git lfs version
mkdir -p .local
checkout() {
    local url=$1 destination=$2 revision=$3
    if [[ ! -d "$destination" ]]; then
        git clone "$url" "$destination"
        git -C "$destination" checkout "$revision"
    fi
    if [[ $(git -C "$destination" rev-parse HEAD) != "$revision" ]]; then
        echo "Unexpected revision in $destination; expected $revision. Inspect before replacing." >&2
        exit 1
    fi
}
checkout https://github.com/NVlabs/GraspGenX.git .local/GraspGenX b9429097728cb1c430dd78b92edf17ba318aad03
checkout https://huggingface.co/adithyamurali/GraspGenXModel \
    .local/GraspGenX/ext/graspgenx_checkpoints 7c834043c11a11417e31d6d5ea9355801e40a2c1
checkout https://huggingface.co/datasets/adithyamurali/gripper_descriptions \
    .local/GraspGenX/ext/gripper_descriptions 19a03c00d19aeaf052d0f6801f0041982d676e8a
git -C .local/GraspGenX/ext/graspgenx_checkpoints lfs pull
# The asset repo's .gitattributes omits *.obj; an explicit pull hydrates these.
git -C .local/GraspGenX/ext/gripper_descriptions lfs pull \
    --include='gripper_descriptions/assets/x_grippers/robotiq_2f_85/**'
sha256sum --check <<'HASHES'
cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e  .local/GraspGenX/ext/graspgenx_checkpoints/release/dis/epoch_1056.pth
8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44  .local/GraspGenX/ext/graspgenx_checkpoints/release/gen/epoch_736.pth
e44e7d80ab1b0b48afbd893abb95da229a5f39cd2593aa71585f3a132ccd644e  .local/GraspGenX/ext/gripper_descriptions/gripper_descriptions/assets/x_grippers/robotiq_2f_85/coll_mesh.obj
HASHES
"$ISAAC_PYTHON" -m venv --system-site-packages .local/graspgenx-env
GPY="$ROOT/.local/graspgenx-env/bin/python"
# Reuse working simulator Torch/NumPy. Upstream's full dependency set includes
# incompatible pins and packages used only by training/visualization demos.
# The released PTv3-vanilla inference model needs no compiled PointNet++ ops.
"$GPY" -m pip install 'diffusers==0.11.1' 'huggingface-hub==0.25.2' \
    'transformers==4.44.2' 'timm==1.0.15' 'trimesh==4.5.3' 'webdataset==1.0.2' \
    'viser==1.1.1' 'torch-geometric==2.8.0.post1' 'pyrender==0.1.45' \
    'python-fcl==0.7.0.11' 'yourdfpy==0.0.56' 'addict==2.4.0' omegaconf scipy h5py scikit-learn
"$GPY" -m pip install --no-deps --no-build-isolation -e .local/GraspGenX
# Docker builds have no CUDA device. Keep the normal install's GPU validation
# enabled by default; the container run instructions perform it after startup.
if [[ "${GRASPGENX_SKIP_RUNTIME_CHECK:-0}" != "1" ]]; then
    "$GPY" extdex_data_collection/autonomous/grasping/graspgenx_worker.py \
        --checkpoint_dir .local/GraspGenX/ext/graspgenx_checkpoints/release \
        --assets_dir .local/GraspGenX/ext/gripper_descriptions/gripper_descriptions/assets \
        --check_runtime
fi
