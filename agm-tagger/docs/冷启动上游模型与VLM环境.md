# 冷启动的基础视觉模型及 Qwen 环境

以下命令面向 Linux NVIDIA 实例。执行前在解压的 `agm-tagger` 目录打开 Bash，准备好 `AGM_COLDSTART_ROOT` 指定的批次、`input/` 和 `inputs.json`。将模型放在可写大盘。相同文件的已有模型目录可直接复用。下载动作只读官方模型仓库，不涉及参考照片。

## OP-04、05、06 与 OP-11

真实运行选用的三个 Hugging Face 发布版本如下。OP-11 基础边界测量使用 OP-05 的掩码。

| 算子 | 固定发布者版本 | 本地子目录 |
|---|---|---|
| OP-04 相对深度 | [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/tree/7581137eff8d4e94f6e796d3baea0e9fa79b22d2) | `depth/` |
| OP-05 人体服饰分割 | [时装微调的 SegFormer B2](https://huggingface.co/mattmdjaga/segformer_b2_clothes/tree/584abc1e1d260e23c0fc627c5217a09b2b461046) | `segformer/` |
| OP-06 开放词汇定位 | [Grounding DINO Base](https://huggingface.co/IDEA-Research/grounding-dino-base/tree/12bdfa3120f3e7ec7b434d90674b3396eccf88eb) | `grounding/` |

在装有 Hugging Face Hub 的有网准备机下载。可先用 `python3 -m pip install huggingface_hub` 安装 `hf` 命令。已持有相同文件的机器执行最后一行验证即可。三个模型文件及其余 10 个配置、预处理和分词文件的实测 SHA-256 见[文件校验清单](../configs/checksums/l1-publisher-files.txt)。

```bash
set -eu
CODE="$(pwd -P)"
RUN="$(cd "${AGM_COLDSTART_ROOT:?请先指定批次根目录}" && pwd -P)"
L1_MODELS=/data/agm/models/base-probes
mkdir -p "$L1_MODELS"
hf download depth-anything/Depth-Anything-V2-Large-hf --revision 7581137eff8d4e94f6e796d3baea0e9fa79b22d2 \
  --local-dir "$L1_MODELS/depth" --include config.json preprocessor_config.json model.safetensors
hf download mattmdjaga/segformer_b2_clothes --revision 584abc1e1d260e23c0fc627c5217a09b2b461046 \
  --local-dir "$L1_MODELS/segformer" --include config.json preprocessor_config.json model.safetensors
hf download IDEA-Research/grounding-dino-base --revision 12bdfa3120f3e7ec7b434d90674b3396eccf88eb \
  --local-dir "$L1_MODELS/grounding" --include config.json preprocessor_config.json model.safetensors \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt
(cd "$L1_MODELS" && sha256sum -c "$CODE/configs/checksums/l1-publisher-files.txt")
```

在兼容 CUDA 的 Torch/torchvision Python 3.11 环境内补装 `transformers==4.57.3`、`pyarrow==21.0.0`、`OpenEXR==3.3.5` 和项目依赖。以下以 `L1_PY` 表示该解释器。如果接续主 README，沿用其中的 `L1_PY`、`L1_CONFIG`。与 Qwen 的 Transformers 大版本不同，请分开安装。

```bash
L1_PY="${L1_PY:-/data/agm/envs/base-probes/bin/python}"
L1_CONFIG="${L1_CONFIG:-$RUN/l1-models.json}"
"$L1_PY" -m pip install -e "$CODE" 'transformers==4.57.3' 'pyarrow==21.0.0' 'OpenEXR==3.3.5'
"$L1_PY" -c 'import torch, torchvision, transformers, pyarrow, OpenEXR; assert torch.cuda.is_available()'
"$L1_PY" - "$L1_CONFIG" "$L1_MODELS" <<'PY'
from pathlib import Path
import json, sys
path, model = map(Path, sys.argv[1:])
model = model.resolve()
c = {
    "OP-04": {"device":"cuda", "weights":str(model/"depth")},
    "OP-05": {"device":"cuda", "backend":"segformer", "weights":str(model/"segformer")},
    "OP-06": {"device":"cuda", "weights":str(model/"grounding"), "threshold":0.30, "text_threshold":0.25},
    "OP-11": {},
}
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("x", encoding="utf-8") as f:
    json.dump(c, f, indent=2)
PY
```

配置文件只创建一次。已有同一份配置时可复用。接着执行主 README 第二节，或直接用下面的同一条 L1 命令，保留 `$RUN/l1` 作为后续各阶段的输入。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$CODE/src"
flock -w 2400 "${AGM_GPU_LOCK:-/tmp/agm-coldstart-gpu.lock}" \
  "$L1_PY" "$CODE/scripts/run_image_probes.py" --image "$RUN/input" \
  --config "$L1_CONFIG" --out "$RUN/l1" --ops OP-05 OP-04 OP-11
```

上述命令在 `$RUN/l1/<SHA>/OP-05/foreground.png` 留下前景。OP-06 仍须等待 Qwen 给出真实候选、完成英文定位词映射后，再使用 `--ops OP-06 --phrases-json "$RUN/ground-input-en.json" --out "$RUN/ground"` 及同一份 L1 配置。每次使用新的子输出目录。

## Qwen3.5-9B 双图推理

【已证实】原环境读取本地 Qwen3.5-9B，以 BF16 推理。四片权重、配置、视觉预处理器、聊天模板、分词器和权重索引共九项有实读哈希。已将九项哈希与 Qwen 官方固定发布的文件逐项核对。[官方模型修订](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [九项校验清单](../configs/checksums/qwen35-serving-files.txt)

```bash
export AGM_MODEL_PATH=/data/agm/models/Qwen3.5-9B
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir "$AGM_MODEL_PATH" --include '*.json' '*.txt' '*.jinja' '*.safetensors'
(cd "$AGM_MODEL_PATH" && sha256sum -c "$CODE/configs/checksums/qwen35-serving-files.txt")
```

优云实测环境是 Linux x86_64、Python 3.12、vLLM 0.31.0、Torch 2.13.0+cu132、Transformers 5.17.0。脚本需要 `bash`、`curl`、`flock`、`setsid`。有兼容环境时将 `AGM_VLM_ENV` 指向包含 `bin/vllm` 的环境。新机可用独立 Python 3.12 环境按下面的版本安装；CUDA wheel 源及驱动需与目标机匹配。PyPI 元数据对 vLLM 0.31.0 指定 torch 2.13.0、torchvision 0.28.0；安装器解析到的实际 CUDA 构建可通过下方命令检查。[vLLM 发行信息](https://pypi.org/project/vllm/0.31.0/)

```bash
export AGM_VLM_ENV=/data/agm/envs/qwen-vllm
python3.12 -m venv "$AGM_VLM_ENV"
"$AGM_VLM_ENV/bin/python" -m pip install 'vllm==0.31.0' 'transformers==5.17.0' PyYAML Pillow
"$AGM_VLM_ENV/bin/python" -c 'import torch, transformers, vllm; assert torch.cuda.is_available(); print(vllm.__version__, torch.__version__, torch.version.cuda, transformers.__version__)'
"$AGM_VLM_ENV/bin/vllm" --version
PYTHONPATH="$CODE/src" "$AGM_VLM_ENV/bin/python" -c 'from agm_tagger.models import ContentCall, EnumCall; import yaml; from PIL import Image'
```

视觉服务和请求程序可以分别指定解释器。若 vLLM 的 venv 不含项目客户端依赖，设置 `AGM_PYTHON` 为可执行最后一条导入检查的 Python。原优云镜像曾遇到音频扩展的 CUDA 动态库与 Torch 不匹配，现场仅在专用视觉环境中处置。新主机需以服务实际启动及一张内部图片的结构化回执验收。设置批次、模型、服务环境路径后，按主 README 的顺序运行 `bash scripts/serve_coldstart_batch.sh draft` 和 `review`，两者之间完成 OP-06 分流。
