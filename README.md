<div align="center">

# FoMoVLA: Bridging Visual Foresight and Motion Guidance for Vision-Language-Action Models

<h3>AAAI 2027</h3>

<p>
  <a href="https://github.com/ailiwei17">Wei Li</a><sup>1*</sup>,
  <a href="https://peggypeppa.github.io/">Peijin Jia</a><sup>1*</sup>,
  <a href="https://github.com/may210297">Yuan Ma</a><sup>1*‡</sup>,
  <a href="https://sprinter1999.github.io/website/">Xuefeng Jiang</a><sup>2</sup>,
  <a href="https://github.com/Promisery">Titong Jiang</a><sup>3</sup>,
  <a href="https://ict.cas.cn/sourcedb/cn/jssrck/202504/t20250429_7635508.html">Sheng Sun</a><sup>2</sup>,<br>
  Yujian Li<sup>1</sup>,
  Xin Wen<sup>1</sup>,
  Han Hong<sup>1</sup>,
  Zhikang Liu<sup>1</sup>,
  Bailin Li<sup>1</sup>,
  <a href="https://zhankunliauto.github.io/">Kun Zhan</a><sup>1†</sup>
</p>

<p>
  <sup>1</sup>LiAuto &nbsp;&nbsp;&nbsp;
  <sup>2</sup>Institute of Computing Technology, CAS &nbsp;&nbsp;&nbsp;
  <sup>3</sup>Tsinghua University<br>
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>‡</sup>Project lead &nbsp;&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2607.14739"><img src="https://img.shields.io/badge/arXiv-2607.14739-b31b1b.svg?style=flat-square" alt="arXiv"></a>
  <a href="https://liauto-research.github.io/FoMoVLA/"><img src="https://img.shields.io/badge/Project_Page-FoMoVLA-1d4ed8.svg?style=flat-square" alt="Project Page"></a>
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="https://img.shields.io/badge/Venue-AAAI_2027-111827.svg?style=flat-square" alt="AAAI 2027"></a>
  <a href="https://github.com/starVLA/starVLA"><img src="https://img.shields.io/badge/Built_on-StarVLA-047857.svg?style=flat-square" alt="Built on StarVLA"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"></a>
</p>

</div>

---

<p align="center">
  <img src="./assets/framework_overview.png" width="98%" alt="Overview of FoMoVLA">
</p>

> **TL;DR:** **FoMoVLA** augments Vision-Language-Action (VLA) representations during training by coupling compact `<Foresight>` feature prediction (*where to go*) with patch-aligned sparse 2D point tracking (*how to move*) through a zero-initialized **Future-Conditioned Cross-Attention (FCCA)** module. At inference, all auxiliary branches and teacher models are discarded, adding **zero extra parameters** and **zero external tracker dependencies** while achieving state-of-the-art manipulation performance on **LIBERO (98.8%)**, **LIBERO-Plus Zero-Shot OOD (80.5%)**, and **RoboCasa GR-1 Tabletop (56.9%)**.

---

## News

- **[2026/12]** **FoMoVLA** is accepted to **AAAI 2027**! Official training, zero-overhead evaluation, and qualitative visualization code released (`FoMoVLAGR00T`, `FoMoVLAPI`, and `FoMoVLAOFT`).
- **[2026/07]** Paper available on [arXiv](https://arxiv.org/abs/2607.14739) and rollout videos available on the [Project Page](https://liauto-research.github.io/FoMoVLA/).

---

## Method Overview

<table>
<tr>
<td width="44%" valign="middle">
  <img src="./assets/architecture_comparison.png" width="100%" alt="Architecture Comparison">
</td>
<td width="56%" valign="middle">

1. **Goal-Aware Sequence & Asymmetric Mask**: Input tokens follow `Instruction -> Current Image -> <Foresight> -> Action` under a structured 4D SDPA mask so image tokens attend causally to language instructions while $K=16$ `<Foresight>` tokens exchange context bidirectionally.
2. **Compact Visual Foresight**: A 2-layer ViT MAE decoder expands the $K=16$ `<Foresight>` tokens to reconstruct $M=64$ future patch features distilled from an EMA vision teacher ($\mu=0.999$) via cosine similarity loss.
3. **Patch-Aligned 2D Point Tracking**: Maps each $8\times 8$ compressed visual token center to pixel space and predicts $T$-step normalized displacements, visibility logits, and 2nd-order trajectory smoothness supervised by a frozen CoTracker-v3 teacher.
4. **Zero-Initialized FCCA**: Conditions the 64 spatial image tokens on the 16 `<Foresight>` tokens prior to displacement decoding, reducing moving-point trajectory error by **39.5%** (`3.8 px -> 2.3 px`) and lifting `Survival@10px` from **78.0% to 95.3%**.
5. **Zero-Overhead Deployment**: All 60.7M auxiliary modules are dropped at test time (`inference_only=True`), retaining the exact **4599.3M** parameter footprint with only **+9.4 ms** median H20 latency and **+0.1 GB** VRAM.

</td>
</tr>
</table>

---

## Experimental Results

### Main Manipulation & Zero-Shot Generalization Benchmarks

| Benchmark | Setting | Policy Framework | Base Backbone | **FoMoVLA (Ours)** | Gain |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **LIBERO** (4 Suites, 40 Tasks) | Standard (`T=8`) | `FoMoVLAGR00T` | 96.5% | **98.8%** | **+2.3%** |
| **LIBERO-Long** (10 Long-Horizon Tasks) | Long-Horizon (`T=8`) | `FoMoVLAGR00T` | 92.0% | **97.6%** | **+5.6%** |
| **LIBERO-Plus** (7 Axes, 10,030 Trials) | Zero-Shot OOD | `FoMoVLAGR00T` | 74.1% *(StarVLA)* | **80.5%** | **+6.4%** |
| **RoboCasa GR-1 Tabletop** (24 Tasks) | Egocentric Humanoid (`T=16`) | `FoMoVLAGR00T` | 47.8% | **56.9%** | **+9.1%** |

### Cross-Backbone Generalization Across VLA Action Heads (LIBERO)

| Base Framework | FoMoVLA Framework | Action Decoder | Spatial | Object | Goal | Long | **Avg.** | Gain (Long / Avg.) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `StarVLA-GR00T` | **`FoMoVLAGR00T`** | Flow-Matching DiT-B | 98.4 | 99.6 | 99.4 | 97.6 | **98.8** | **+5.6 / +2.3** |
| `StarVLA-π` | **`FoMoVLAPI`** | Layerwise Flow-Matching DiT | 98.2 | 98.6 | 98.0 | 96.6 | **97.9** | **+8.2 / +2.2** |
| `StarVLA-OFT` | **`FoMoVLAOFT`** | Parallel Action-Token MLP | 99.0 | 99.4 | 99.0 | 94.8 | **98.0** | **+1.0 / +1.4** |

<details>
<summary><b>Click to expand full comparison against 16 external VLA, foresight, and tracking baselines on LIBERO</b></summary>

<br>

| Type | Method | Venue | Spatial | Object | Goal | Long | **Avg.** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| VLA / WAM | GR00T-N1.5 | arXiv '25 | 92.0 | 92.0 | 86.0 | 76.0 | 86.5 |
| VLA / WAM | $\pi_0$ | RSS '25 | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 |
| VLA / WAM | Fast-WAM | arXiv '26 | 98.2 | **100.0** | 97.0 | 95.2 | 97.6 |
| VLA / WAM | X-VLA | ICLR '26 | 98.2 | 98.6 | 97.8 | 97.6 | 98.1 |
| VLA / WAM | LangForce | ICML '26 | 99.2 | 99.6 | **99.4** | 95.2 | 98.4 |
| VLA / WAM | LingBot-VA | RSS '26 | 98.5 | 99.6 | 97.2 | **98.5** | 98.5 |
| VLA / WAM | Cosmos Policy | ICLR '26 | 98.1 | **100.0** | 98.2 | 97.6 | 98.5 |
| VLA / WAM | Spatial Forcing | ICLR '26 | **99.4** | 99.6 | 98.8 | 96.0 | 98.5 |
| Future Prediction | WorldVLA | arXiv '25 | 87.6 | 96.2 | 83.4 | 60.0 | 81.8 |
| Future Prediction | DreamVLA | NeurIPS '25 | 97.5 | 94.0 | 89.5 | 89.5 | 92.6 |
| Future Prediction | UniVLA | RSS '25 | 96.5 | 96.8 | 95.6 | 92.0 | 95.2 |
| Future Prediction | LaRA-VLA | ICML '26 | 96.4 | 99.8 | 98.6 | 96.6 | 97.9 |
| Future Prediction | HiF-VLA | CVPR '26 | 98.8 | 99.4 | 97.4 | 96.4 | 98.0 |
| Point Tracking | FlowVLA | arXiv '25 | 93.2 | 95.0 | 91.6 | 72.6 | 88.1 |
| Point Tracking | GeoPredict | CVPR '26 | 98.0 | 98.2 | 95.7 | 94.0 | 96.5 |
| Point Tracking | JOPAT | arXiv '26 | 97.2 | 98.9 | 98.4 | 96.4 | 97.8 |
| **Ours** | **FoMoVLA (`FoMoVLAGR00T`)** | **AAAI '27** | 98.4 | 99.6 | **99.4** | 97.6 | **98.8** |

</details>

---

## Qualitative Visualizations

<p align="center">
  <img src="./assets/libero_qualitative.png" width="49%" alt="LIBERO Qualitative Results">
  <img src="./assets/robocasa_qualitative.png" width="49%" alt="RoboCasa Egocentric Qualitative Results">
</p>
<p align="center">
  <sub><b>Left:</b> LIBERO future PCA feature reconstructions, 2D point trajectory predictions, and cosine-distance change heatmaps. <b>Right:</b> RoboCasa GR-1 egocentric predictions disentangling head-camera ego-motion from local manipulation trajectories.</sub>
</p>

---

## Repository Structure

```text
FoMoVLA/
├── assets/                          # Architecture diagrams & qualitative visualizations
├── configs/
│   ├── deepspeed/                   # DeepSpeed ZeRO-2 / ZeRO-3 configs
│   ├── libero/                      # LIBERO configs (GR00T, PI, OFT)
│   └── robocasa/                    # RoboCasa GR-1 Tabletop config (GR00T)
├── fomovla/
│   ├── dataloader/                  # LeRobot VLA + LLaVA-JSON VLM co-training dataloaders
│   ├── deployment/                  # WebSocket policy server & evaluation client utilities
│   ├── model/
│   │   ├── framework/
│   │   │   ├── base_framework.py        # BasePolicyFramework & zero-overhead from_pretrained()
│   │   │   ├── spatiotemporal_mixin.py  # Shared <Foresight> + 8x8 CoTracker + FCCA supervision
│   │   │   ├── fomovla_gr00t.py         # FoMoVLAGR00T (Flow-Matching DiT-B head)
│   │   │   ├── fomovla_pi.py            # FoMoVLAPI (Layerwise Flow-Matching DiT head)
│   │   │   └── fomovla_oft.py           # FoMoVLAOFT (Action-Token MLP L1 head)
│   │   └── modules/
│   │       ├── foresight_motion.py      # ForesightMAEDecoder, FCCA, PointTrackProjector, PointVisibilityHead
│   │       ├── vlm/qwen3_vl.py          # Qwen3-VL wrapper with text-first 4D bidirectional <Foresight> mask
│   │       └── action_model/            # GR00T, LayerwiseFM, and MLP action decoders
│   └── training/
│       └── train_fomovla.py         # Accelerate + DeepSpeed trainer with EMA teacher updates
├── benchmarks/
│   ├── libero/                      # LIBERO & LIBERO-Plus preparation and rollout evaluators
│   └── robocasa/                    # RoboCasa GR-1 Tabletop download, registry, and sim evaluators
├── scripts/
│   ├── train/                       # Multi-GPU training launchers (LIBERO & RoboCasa)
│   └── eval/                        # Closed-loop evaluation launchers (LIBERO, LIBERO-Plus, RoboCasa)
└── tools/
    ├── convert_legacy_checkpoint.py # Migrate pre-release checkpoints to FoMoVLA 1.0
    └── visualize/                   # 7-panel foresight PCA & trajectory visualization scripts
```

---

## Installation & Preparation

### 1. Environment Setup

```bash
git clone https://github.com/may210297/FoMoVLA.git
cd FoMoVLA

conda create -n fomovla python=3.10 -y
conda activate fomovla

# Install core + training + evaluation dependencies
pip install -e ".[training,eval]"
```

### 2. Pretrained Backbone & CoTracker-v3 Teacher

1. **VLM Backbone**: Download [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) to `playground/Pretrained_models/Qwen3-VL-4B-Instruct`.
2. **CoTracker-v3 Teacher *(Required for Training Only, NOT needed for Evaluation or Deployment)***:

```bash
mkdir -p playground/Pretrained_models/cotracker
git clone https://github.com/facebookresearch/co-tracker.git playground/Pretrained_models/co-tracker

wget -O playground/Pretrained_models/cotracker/scaled_offline.pth \
  https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth
```

### 3. Dataset Preparation

```bash
# 1. LIBERO LeRobot suites (spatial, object, goal, 10)
bash benchmarks/libero/prepare.sh playground/Datasets/LIBERO

# 2. RoboCasa GR-1 Tabletop (fourier_gr1_unified_1000)
python -m benchmarks.robocasa.download playground/Datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim

# 3. LIBERO-Plus (for zero-shot OOD evaluation, inside your LIBERO-Plus environment)
LIBERO_HOME=/path/to/LIBERO-plus bash benchmarks/libero/plus/prepare.sh
```

---

## Training

All canonical hyperparameters from the AAAI 2027 paper ($K=16$ `<Foresight>` tokens, $8\times 8$ patch-aligned tracking grid, $\mu=0.999$ EMA teacher, $\lambda_1=0.1$, $\lambda_2=0.3$, $\lambda_{\text{smooth}}=0.1$, 8-head zero-init FCCA, DeepSpeed ZeRO-2) are pre-configured in `configs/`. Any config field can be overridden via OmegaConf `key=value` arguments (append `--cotrain` when co-training with VLM data):

```bash
# 1. Main Model (FoMoVLAGR00T) on LIBERO (8 GPUs, 30K steps)
bash scripts/train/train_libero_gr00t.sh \
  framework.qwenvl.base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct \
  datasets.vla_data.data_root_dir=playground/Datasets/LIBERO \
  run_root_dir=results run_id=fomovla_libero_gr00t

# 2. Main Model (FoMoVLAGR00T) on RoboCasa GR-1 Tabletop (16 GPUs, 100K steps)
bash scripts/train/train_robocasa_gr00t.sh \
  framework.qwenvl.base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct \
  datasets.vla_data.data_root_dir=playground/Datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim \
  run_root_dir=results run_id=fomovla_robocasa_gr00t

# 3. Cross-Backbone Variants on LIBERO (FoMoVLAPI / FoMoVLAOFT)
bash scripts/train/train_libero_pi.sh \
  framework.qwenvl.base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct \
  datasets.vla_data.data_root_dir=playground/Datasets/LIBERO \
  run_root_dir=results run_id=fomovla_libero_pi

bash scripts/train/train_libero_oft.sh \
  framework.qwenvl.base_vlm=playground/Pretrained_models/Qwen3-VL-4B-Instruct \
  datasets.vla_data.data_root_dir=playground/Datasets/LIBERO \
  run_root_dir=results run_id=fomovla_libero_oft
```

---

## Evaluation & Visualization

### 1. Zero-Overhead Closed-Loop Evaluation

`BasePolicyFramework.from_pretrained(..., inference_only=True)` automatically omits all auxiliary heads and teacher models. Launch the WebSocket policy server in one terminal and the simulator client in another:

```bash
# Terminal 1: Start zero-overhead policy server
python -m fomovla.deployment.model_server.server_policy \
  --ckpt_path results/fomovla_libero_gr00t/checkpoints/step_30000.pt \
  --port 10093 --use_bf16

# Terminal 2a: Evaluate on LIBERO (libero_spatial | libero_object | libero_goal | libero_10)
bash scripts/eval/eval_libero.sh \
  --args.pretrained-path results/fomovla_libero_gr00t/checkpoints/step_30000.pt \
  --args.task-suite-name libero_10 \
  --args.num-trials-per-task 20 \
  --args.port 10093

# Terminal 2b: Zero-Shot OOD Evaluation on LIBERO-Plus
bash scripts/eval/eval_libero_plus.sh \
  --args.pretrained-path results/fomovla_libero_gr00t/checkpoints/step_30000.pt \
  --args.task-suite-name libero_10 \
  --args.port 10093

# Terminal 2c: Evaluate on RoboCasa GR-1 Tabletop
bash scripts/eval/eval_robocasa.sh \
  --port 10093
```

### 2. Qualitative Foresight & Trajectory Rendering

```bash
python -m tools.visualize.render_foresight_and_tracks_libero \
  --config configs/libero/fomovla_qwen3vl4b_gr00t.yaml \
  --checkpoint results/fomovla_libero_gr00t/checkpoints/step_30000.pt \
  --ema-checkpoint results/fomovla_libero_gr00t/vision_ema_30000.pt \
  --output results/vis_libero.png

python -m tools.visualize.render_foresight_and_tracks_robocasa \
  --config configs/robocasa/fomovla_qwen3vl4b_gr00t.yaml \
  --checkpoint results/fomovla_robocasa_gr00t/checkpoints/step_100000.pt \
  --ema-checkpoint results/fomovla_robocasa_gr00t/vision_ema_100000.pt \
  --output results/vis_robocasa.png
```

*(To migrate pre-release checkpoints to the clean 1.0 schema, run `python -m tools.convert_legacy_checkpoint --input_dir <legacy_run> --output_dir <clean_run>`.)*

---

## Acknowledgements

**FoMoVLA** is built directly upon the modular **[StarVLA](https://github.com/starVLA/starVLA)** open-source codebase. We sincerely thank the StarVLA authors and community for providing a clean, extensible foundation for Vision-Language-Action research.

We also gratefully acknowledge the open-source contributions of:
- **[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)** for the pretrained vision-language backbone;
- **[CoTracker-v3](https://github.com/facebookresearch/co-tracker)** for the dense/sparse 2D point tracking teacher;
- **[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)** for the flow-matching DiT action head design and humanoid tabletop simulation assets;
- **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)**, **[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)**, and **[RoboCasa](https://github.com/robocasa/robocasa)** for the robotic manipulation benchmarks and simulation environments.

---

## Citation

If you find **FoMoVLA** useful in your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{li2027fomovla,
  title     = {FoMoVLA: Bridging Visual Foresight and Motion Guidance for Vision-Language-Action Models},
  author    = {Wei Li and Peijin Jia and Yuan Ma and Xuefeng Jiang and Titong Jiang and Sheng Sun and Yujian Li and Xin Wen and Han Hong and Zhikang Liu and Bailin Li and Kun Zhan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2607.14739}
}
```

---

## License

This repository is released under the [MIT License](./LICENSE). Core VLA infrastructure is adapted from [StarVLA](https://github.com/starVLA/starVLA) (MIT License), and RoboCasa simulation evaluation wrappers retain their upstream [Apache-2.0 License](./LICENSES/Apache-2.0.txt).
