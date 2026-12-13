# LIBERO-10 双壶任务的局部成功入库实验

目标任务是默认顺序的 ID `8`，BDDL 为 `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove.bddl`。三组使用完整指令 `put both moka pots on the stove`、官方冻结 `pi05_libero` JAX 权重、种子 `7`、10 步仿真等待和最多 520 步实际策略动作。两组 DTW 共用原配置和容量，每次启动从空记忆开始，同一配置内在线累积经验。

## 同步提交

笔记本在仓库根目录生成本地分支的 Git bundle，并把 `rts-local-success.bundle` 传到服务器。bundle 包含 Git 历史和已提交的源码。两边分别安装虚拟环境。

```powershell
git rev-parse HEAD
git bundle create ..\rts-local-success.bundle local-success-memory
py -3.10 -B -m unittest discover -s tests
```

在服务器上从 bundle 创建检出，或在已有检出里 `git fetch /path/to/rts-local-success.bundle local-success-memory` 后检出 `FETCH_HEAD`。核对两台机器的 `git rev-parse HEAD`。

```bash
git clone -b local-success-memory /path/to/rts-local-success.bundle Retrieve-then-Steer
cd Retrieve-then-Steer
git rev-parse HEAD
```

## Linux 环境

以下命令在仓库根目录用 Bash 运行。Ubuntu 安装 Git LFS、构建工具和 EGL/OpenGL 用户态库的示例为 `sudo apt-get install git git-lfs build-essential libegl1 libgl1 libglvnd0`。先用 `nvidia-smi` 确认 RTX 5090 和 NVIDIA 驱动可见。下面的策略环境使用 CUDA 12.9 wheel，选用支持 RTX 5090 的 R575 或更新驱动。RTX 5090 的计算能力为 `12.0`。 [NVIDIA GPU 表](https://developer.nvidia.com/cuda-gpus) [CUDA 12.9 发布说明](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html)

### 策略服务，Python 3.11

使用 [仓库环境说明](README.md) 中的 OpenPI lockfile。该 lockfile 在 Linux x86-64 为 PyTorch 选择 CUDA 12.6 和 cuDNN 9.5。下面在策略虚拟环境中安装同版本的 CPU PyTorch wheel 供 OpenPI 导入，并给 JAX 0.5.3 使用支持 Blackwell 的 CUDA 12.9 和 cuDNN 9.10.1。以实际 JAX GPU 调用和模型短跑作为兼容性检查。 [PyTorch wheel 索引](https://pytorch.org/get-started/previous-versions/) [cuDNN 支持矩阵](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.1/reference/support-matrix.html)

```bash
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
uv python install 3.11 3.8
(cd openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11 --no-dev)
POLICY="$PWD/openpi/.venv/bin/python"

uv pip install --python "$POLICY" --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu'
uv pip install --python "$POLICY" \
  'jax-cuda12-plugin[with-cuda]==0.5.3' \
  'nvidia-cuda-runtime-cu12==12.9.37' 'nvidia-cuda-nvcc-cu12==12.9.41' \
  'nvidia-cuda-nvrtc-cu12==12.9.41' 'nvidia-nvjitlink-cu12==12.9.41' \
  'nvidia-cublas-cu12==12.9.0.13' 'nvidia-cudnn-cu12==9.10.1.4' \
  'nvidia-cusparse-cu12==12.5.9.5' 'nvidia-cusolver-cu12==11.7.4.40'
uv pip check --python "$POLICY"

unset LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "$POLICY" - <<'PY'
import jax
import jax.numpy as jnp

print(jax.__version__, jax.devices())
assert jax.devices()[0].platform == 'gpu'
x = jnp.ones((128, 128), dtype=jnp.bfloat16)
print(jax.jit(lambda a: a @ a)(x).block_until_ready()[0, 0])
PY

export PI05_CKPT="$("$POLICY" -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero/'))")"
test -d "$PI05_CKPT/params" && test -d "$PI05_CKPT/assets"
```

权重来源为 [OpenPI 的 LIBERO 评估说明](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md)。再次运行 `uv sync` 会按上游锁文件同步策略虚拟环境，之后需重新应用上面的 Blackwell wheel 配置。

### LIBERO 仿真，Python 3.8

沿用仓库的两份依赖清单，将 Numba 和 llvmlite 配成支持 NumPy 1.22.4 的版本。仿真用 EGL 渲染，Torch 在 CPU 上读取初始状态。 [Numba 版本兼容表](https://numba.readthedocs.io/en/stable/user/installing.html#version-support-information)

```bash
uv venv --python 3.8 openpi/examples/libero/.venv
SIM="$PWD/openpi/examples/libero/.venv/bin/python"
sim_requirements=$(mktemp)
sed -e 's/^numba==0\.53\.1$/numba==0.56.4/' \
    -e 's/^llvmlite==0\.36\.0$/llvmlite==0.39.1/' \
    openpi/examples/libero/requirements.txt > "$sim_requirements"
uv pip install --python "$SIM" -r "$sim_requirements" \
  -r openpi/third_party/libero/requirements.txt \
  -e openpi/packages/openpi-client -e openpi/third_party/libero 'websockets==13.1' \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match
rm "$sim_requirements"
uv pip check --python "$SIM"

CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$SIM" - <<'PY'
import mujoco
import robosuite
import torch

print(mujoco.__version__, robosuite.__version__, torch.__version__)
context = mujoco.GLContext(32, 32)
context.make_current()
context.free()
PY
```

## 三组启动与短跑

以下函数依次启动三组，各自生成新的结果目录和日志目录。每次 `run_libero.py` 启动独立策略进程。默认开闭阈值以 Panda 两指 qpos 之差计算，开时增大，关时减小，关节限位给出的标称范围是 `0–0.08 m`。先用录像对齐真实抓持和释放帧，再以日志中的双指 qpos 校准。 [robosuite 1.4.1 Panda 夹爪模型](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.1/robosuite/models/assets/grippers/panda_gripper.xml)

```bash
local_flags=(--local-success --gripper-open-threshold 0.065 --gripper-close-threshold 0.045 \
  --gripper-confirm-frames 3 --local-pre-steps 10 --local-stable-steps 5)

run_three() {
  local tag=$1 states=$2
  shift 2
  local common=(--checkpoint "$PI05_CKPT" --policy-gpu 0 --tasks 8 --states "$states" --seed 7)
  "$POLICY" experiments/scripts/run_libero.py "${common[@]}" --method baseline \
    --output "experiments/runs/${tag}_baseline" --log-root "experiments/logs/${tag}_baseline" "$@"
  "$POLICY" experiments/scripts/run_libero.py "${common[@]}" --method dtw \
    --output "experiments/runs/${tag}_dtw" --log-root "experiments/logs/${tag}_dtw" "$@"
  "$POLICY" experiments/scripts/run_libero.py "${common[@]}" --method dtw "${local_flags[@]}" \
    --output "experiments/runs/${tag}_local" --log-root "experiments/logs/${tag}_local" "$@"
}

calibration_states=0,3,4,12,13
run_three moka_calib "$calibration_states" --dry-run
run_three moka_calib "$calibration_states" --save-videos
```

校准组选取 5 个初始状态，包含归档 DTW 曾失败的 `4,12,13`。从局部成功组录像定位一壶放稳、另一壶未完成的失败轮次，用同一 `state_id` 核对以下内容。

1. `eval.log` 中的 `[libero]` 行记录实际任务 ID、任务名、指令和 BDDL。`[local_success] rollout` 包含两壶的 `On` 与双侧指尖接触、每步实际 qpos、闭合和释放步、首次 `On`、稳定确认步与入库区间。`frames[0]` 对应等待结束后的观测，随后每帧对应一步实际策略动作。
2. `executed_prefixes` 和 `segments[*].interval` 使用从 1 开始的闭区间。`predicted_chunk_lengths` 应为 10。原记忆结构存储完整 10 步模型预测，入库依据是同一推理的前 5 步均已执行且全部落在一个已验证区间内。`server.log` 的 `recovered_chunks` 使用从 0 开始的推理索引。
3. 对同一失败轮次，复核 `server.log` 中的 `success=False`、`recovered` 和 `recovered_chunks`。没有有效区间的失败轮次应显示 `recovered=0`。查看后续轮次的检索行，找出回收条目参加先验构造的实际记录。

```bash
grep -E '^INFO:root:\[libero\]|^INFO:root:\[memory\] task=|\[memory\] summary:' \
  experiments/logs/moka_calib_local/task_08/{eval,server}.log
grep -E 'recovered_in_prior=[1-9][0-9]*' \
  experiments/logs/moka_calib_local/task_08/server.log
```

根据视频和逐步 qpos 调整 `local_flags`，重新运行校准时换一个 `tag`。如果需要增加校准状态，将这些状态也从下面三组共用的正式状态列表中排除。确认真实回收后固定阈值，再启动正式评估。

## 正式评估与日志

以下命令按升序运行剩余 45 个状态，每组使用相同顺序、种子和步数预算。两组 DTW 各自启动空记忆，标定过程中积累的经验随标定进程结束而释放。

```bash
formal_states=$("$POLICY" -c 'print(",".join(str(i) for i in range(50) if i not in {0, 3, 4, 12, 13}))')
run_three moka_formal "$formal_states" --dry-run
run_three moka_formal "$formal_states"
```

| 组别 | 校准和正式日志，`TAG=moka_calib` 或 `moka_formal` | 结果 |
|---|---|---|
| 原版 π₀.₅ | `experiments/logs/${TAG}_baseline/all_tasks/{eval,server}.log` | `experiments/runs/${TAG}_baseline/summary.json` |
| Memory + DTW | `experiments/logs/${TAG}_dtw/task_08/{eval,server}.log` | `experiments/runs/${TAG}_dtw/summary.json` |
| 局部成功入库 | `experiments/logs/${TAG}_local/task_08/{eval,server}.log` | `experiments/runs/${TAG}_local/summary.json` |

局部组校准录像在 `experiments/runs/moka_calib_local/task_08/videos/`，文件名含 `state_id`。原版两组沿用按任务和结果生成的文件名，同一结果的后续录像会覆盖前一份。

`summary.json` 中 `successes` 是官方整轮成功次数，`recovered_entries` 是失败轮次提交的条目数，`recovered_pre_dtw` 和 `recovered_post_dtw` 分别统计通过视觉初筛与经 DTW 保留的条目出现次数。`recovered_in_prior` 是累加的参与条目次数，`priors_with_recovered` 是至少使用一个回收条目的先验构造次数。同一条目可能在多次推理中被使用。

```bash
"$POLICY" - <<'PY'
import json
from pathlib import Path

keys = ('episodes', 'successes', 'recovered_entries', 'recovered_pre_dtw',
        'recovered_post_dtw', 'recovered_in_prior', 'priors_with_recovered')
for tag in ('moka_calib', 'moka_formal'):
    for method in ('baseline', 'dtw', 'local'):
        path = Path(f'experiments/runs/{tag}_{method}/summary.json')
        data = json.loads(path.read_text())
        print(tag, method, {k: data[k] for k in keys})
PY
```

RTX 5090 的环境检查、真实阈值标定、回收闭环及正式结果待服务器验证。
