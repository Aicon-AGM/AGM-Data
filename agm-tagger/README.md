# AGM 摄影打标系统 · 工程交接 R2

工程接收一批内部评估用照片，按原始字节去重，运行 OP-01～12，使用 Qwen3.5-9B 起草标签，再把候选实体送回原图核查。每张待审记录保存原句、光学句、九项受控判断、检测框、逐框复判、规则结果和需人工确认的字段。单张普通照片的编辑差分留空。

| 接手人 | 入口 | 交付物 |
|---|---|---|
| 审片员 | 双击[离线人工标注页](tools/gold-notebook.html)，或按[操作手册](docs/人工打标操作手册.md)进入已配置的内网工作台 | 带原图哈希、审片代号、可见证据的判断草稿 |
| 数据管理员 | [Windows 启动器](start-local.cmd)、[系统操作手册](docs/系统操作手册.md)、[Linux 服务](docs/Linux单机启动.md) | 入库记录、去重结果、资产编号 |
| 模型工程师 | 按下文依次运行批次准备、探针、VLM、回图和审阅生成 | 新批次的测量、机器草稿、回执、稽核索引及离线逐图页面 |

## 本版修复了什么

- 运行清单接受单图、非连续编号及任意源文件名。相同字节的原图仅计算一次，清单保留每个来源相对路径。已有结果发生变化时，核对输入清单和回执后使用新的输出位置。
- OP-07、08、09、10、12 增加了权重来源、SHA-256、依赖及分环境命令。手部、身份检索和文字识别可在云实例 CPU 上运行，结构与风格使用 GPU。二维手部结果可供圈证据；三维网格需另行启用 HaMeR。[五项云端探针部署](docs/五项云端探针部署.md)
- 中英文候选按原词及位置提示留档。未找到框的词会被列为证据不足以支持该词；模型返回短句、同义改写或误删可见物时保留原草稿，送人工核对。审片人可指定与原句哈希绑定的精确删除片段。两倍局部复判保存对应框和模型回执。[实体回图与证据交接](docs/实体回图与证据交接.md)
- 审阅页由当前批次生成，提供原图放大、九项判断、十二项实测、逐框局部和人工复核理由。阈值用于给证据分流；手框、OCR 文本、脸框数和近邻距离仍需结合画面判断。

## 在优云跑一个新批次

以下命令在解压后的 `agm-tagger/` 目录、同一个 Bash 终端依次运行。先用一张允许内部评估的照片验证各阶段。将示例路径换成机器上的实际路径。新批次目录与原图库应彼此独立。已部署的实例可以复用旧权重和解释器，`CODE` 要指向本版代码。

### 1. 配置路径并生成输入清单

```bash
set -eu
CODE="$(pwd -P)"
PHOTO_DIR=/data/agm/incoming/new-shoot
RUN=/data/agm/runs/new-shoot-01
L1_PY=/opt/agm/l1/bin/python
L1_CONFIG=/data/agm/config/l1.json
export AGM_VLM_ENV=/opt/agm/vllm
export AGM_MODEL_PATH=/model/ModelScope/Qwen/Qwen3.5-9B
export AGM_COLDSTART_ROOT="$RUN" AGM_PYTHON="$L1_PY"
export PYTHONPATH="$CODE/src"
nvidia-smi
df -h "$(dirname "$PHOTO_DIR")"
"$L1_PY" scripts/prepare_coldstart_batch.py --input "$PHOTO_DIR" --root "$RUN"
df -h "$RUN"
```

检查 `$RUN/inputs.json` 的张数、编号、哈希及 `source_names`。如果一张照片来自多个文件，清单会保留这些名字。新机的 L1 配置应覆盖 OP-04、05、06；默认 OP-11 读取同批前景测量边界。模型地址、配置和环境见 [L1 区域与深度手册](docs/OP04-07图像探针.md)及[上游模型与 VLM 环境](docs/冷启动上游模型与VLM环境.md)。

### 2. 生成物理证据

```bash
"$L1_PY" scripts/run_image_probes.py --image "$RUN/input" --out "$RUN/l1" \
  --config "$L1_CONFIG" --ops OP-05 OP-04 OP-11
"$L1_PY" scripts/run_cpu_probes.py --input "$RUN/input" --output "$RUN/cpu" \
  --foreground-masks "$RUN/l1"
```

接着按[五项云端探针部署](docs/五项云端探针部署.md)核对模型并执行两条命令。使用本次的 `$RUN/input` 与 `$RUN/l1`，将 OP-07～10 写入 `$RUN/features`，将 OP-12 写入 `$RUN/ocr`。先看各运行的退出码、`manifest.json` 的 `errors` 和逐图算子的 `status`。缺失值随原始报告保留。

### 3. 起草、定位、局部复判

```bash
bash scripts/serve_coldstart_batch.sh draft
"$L1_PY" scripts/route_probe_entities.py --root "$RUN" --prepare
"$L1_PY" scripts/run_image_probes.py --image "$RUN/input" --out "$RUN/ground" \
  --config "$L1_CONFIG" --ops OP-06 --phrases-json "$RUN/ground-input-en.json"
"$L1_PY" scripts/route_probe_entities.py --root "$RUN"
bash scripts/serve_coldstart_batch.sh review
```

`draft` 的首轮读图写内容、光学和实体，第二轮结合测量填枚举，并用水平翻转与温度扰动检查分歧。若 `--prepare` 报中文词缺译，在本批 `detector-translations.json` 补上原词到英文检测短语的字面映射，例如 `{"手套":"glove"}`，再从该命令继续。Shell 使用 `set -e`，整段粘贴时失败会结束当前 shell；逐条运行便于在这个人工检查点停下。

OP-06 的 0.30 和 0.60 是框的分流阈值。中间档送全图与两倍局部给 Qwen 复看。无框、单字改写、翻转分歧和缺测量都能在后续审阅中追查。当 `review.json` 的 `rewrite_check.requires_human` 为真，审片人应看原句与局部证据；需要精确编辑时，按[删除片段格式](docs/实体回图与证据交接.md)使用 `review --deletion-spans FILE`。

### 4. 生成待审页面

这些命令供下一批实际使用时执行。取一个新的审阅目录，复制当前批次已授权的原图副本。

```bash
REVIEW="$RUN/review-work"
mkdir "$REVIEW"
"$L1_PY" scripts/export_coldstart_evidence.py "$RUN" "$RUN/review-evidence.tgz"
tar -xzf "$RUN/review-evidence.tgz" -C "$REVIEW"
cp -R "$RUN/input" "$REVIEW/input"
"$L1_PY" scripts/summarize_coldstart_batch.py "$REVIEW"
"$L1_PY" scripts/render_coldstart_review.py --root "$REVIEW"
```

打开 `$REVIEW/逐图审阅.html` 查图、查框、对照初稿和复核稿。给另一台电脑看图时保留整个审阅目录的相对结构。填写人工判断使用[人工标注页](tools/gold-notebook.html)。摄影负责人按 SHA 对齐意见、确认分歧后再签核。当前无监督蒸馏权重，模型角色及配置见[模型配置](configs/models.yaml)。

## 在解压副本上验证工程

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints.txt -e ".[test]"
.\.venv\Scripts\python.exe scripts\verify.py m1
```

M1 检查数据契约快照并运行基础功能、CPU 测量及冷启动回归测试。摄影域准确率、多人公网协作和整套模型在新 GPU 镜像上的性能需要独立验收。[OpenAPI 接口](contracts/openapi.json) · [CPU 探针说明](docs/CPU探针说明.md) · [基础设施说明](infra/README.md)
