<div align="center">

# PhyDEX
### A Benchmark for Physical Reasoning in Vision-Language-Action Models via Dynamic Extrinsic Dexterity

**Learning physical understanding through throwing beyond the robot’s reach.**

Hao Vo\*, Taisei Hanyu\*, Yuki Ikebe\*, Pham Tri Quang,<br>
Sreevenkata Anjani Tishita Godavarthi, Nghi D. Q. Bui, Daniel Sonntag,<br>
Chase Rainwater, Duy Minh Ho Nguyen, Anh Nguyen, Ngan Le

<sub>* Equal contribution. Full affiliations are available on the project page.</sub>

[![Paper](https://img.shields.io/badge/arXiv-2611.26565-b31b1b.svg)](https://arxiv.org/abs/2611.26565)
[![Project](https://img.shields.io/badge/Project-PhyDEX-f4b183)](https://uark-aicv.github.io/PhyDEX/)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-PhyDEX-ffd21e)](https://huggingface.co/datasets/haov3830/PhyDEX)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab)](source/data-collection/Dockerfile)
[![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-5.1-76b900)](source/data-collection/Dockerfile)

**35K trajectories · 143 hours · 9 throwing tasks · 100 kitchen scenes**

[![PhyDEX throwing demonstrations](assets/figures/phydex-showcase.gif)](https://uark-aicv.github.io/PhyDEX/assets/phydex-grid-1080.mp4)

<sub>Animated benchmark showcase. Click for the full-resolution video.</sub>

</div>

PhyDEX benchmarks physical reasoning through grasping, lifting, and throwing beyond the robot’s reach. This release provides simulation tasks and autonomous data generation.

## Nine throwing tasks

Click a preview to watch the video.

| Object family | Static destination | Multiple destinations | Dynamic destination |
|:--|:--:|:--:|:--:|
| **Uniform object** | [![Uniform object, single](assets/figures/tasks/uniform-single.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/uniform-single.mp4) | [![Uniform object, multiple](assets/figures/tasks/uniform-multiple.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/uniform-multiple.mp4) | [![Uniform object, moving](assets/figures/tasks/uniform-moving.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/uniform-moving.mp4) |
| **Irregular object** | [![Irregular object, single](assets/figures/tasks/irregular-single.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/irregular-single.mp4) | [![Irregular object, multiple](assets/figures/tasks/irregular-multiple.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/irregular-multiple.mp4) | [![Irregular object, moving](assets/figures/tasks/irregular-moving.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/irregular-moving.mp4) |
| **Dynamic-mass object** | [![Dynamic-mass object, single](assets/figures/tasks/dynamic-single.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/dynamic-single.mp4) | [![Dynamic-mass object, multiple](assets/figures/tasks/dynamic-multiple.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/dynamic-multiple.mp4) | [![Dynamic-mass object, moving](assets/figures/tasks/dynamic-moving.webp)](https://uark-aicv.github.io/PhyDEX/assets/task-gallery-videos/dynamic-moving.mp4) |


## Generation pipeline

![PhyDEX data-generation pipeline](assets/figures/data-creation.png)

**GraspGen-X** grasp proposals → **cuRobo** pickup planning → **SLSQP** throw optimization → **HDF5 + LeRobot** export.

## Quick start

Follow the [Docker setup](source/data-collection/docker/README.md) to build the environment and mount simulator assets. Enable `INSTALL_GRASPGENX=1` for the default config.

Inside the container, from `source/data-collection`:

```bash
python scripts/autonomous/throwing/collect.py \
  --object uniform/coffee_box/base6 --destination static --scene 8-8 \
  --output_dir /output/uniform_static --num_episodes 10 --headless
```

| Option | Choices / examples |
|:--|:--|
| `--object` | `uniform/coffee_box/base6`, `irregular/drill/base0`, `dynamic/scissors` |
| `--destination` | `static`, `multiple`, `dynamic` |
| `--scene` | `<kitchen>-<style>`, each index 1–10 |

All tasks share [one config](source/data-collection/configs/autonomous/collection.yaml) for physics, cameras, and recording. Moving-target dynamic-mass tasks support `tennis`, `scissors`, and `lighter`.

[**Dataset**](https://huggingface.co/datasets/haov3830/PhyDEX) · [**Task structure**](source/ExtrinsicDexterity/ExtrinsicDexterity/suites/README.md) · [**Collection and replay scripts**](source/data-collection/scripts/autonomous/throwing)

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@misc{vo2026phydex,
  title = {PhyDEX: A Benchmark for Physical Reasoning in Vision-Language-Action Models via Dynamic Extrinsic Dexterity},
  author = {Hao Vo and Taisei Hanyu and Yuki Ikebe and Pham Tri Quang and
            Sreevenkata Anjani Tishita Godavarthi and Nghi D. Q. Bui and
            Daniel Sonntag and Chase Rainwater and Duy Minh Ho Nguyen and
            Anh Nguyen and Ngan Le},
  year = {2026},
  eprint = {2611.26565},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.26565}
}
```

</details>

Built on Isaac Sim, Isaac Lab, RoboCasa, GraspGen-X, cuRobo, and LeRobot. Media: [PhyDEX project website](https://github.com/UARK-AICV/PhyDEX).
