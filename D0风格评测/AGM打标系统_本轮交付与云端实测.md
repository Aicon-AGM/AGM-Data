# AGM 摄影打标系统交付与云端实测

日期为 2026-12-02。日常操作从[系统操作手册](../agm-tagger/docs/系统操作手册.md)开始；摄影人员可以直接打开[离线人工标注页](../agm-tagger/tools/gold-notebook.html)和[人工打标操作手册](../agm-tagger/docs/人工打标操作手册.md)。

## 软件与模型

【已证实】本轮[交付包](../agm-tagger/dist/agm-tagger.zip)共 147441 字节、71 个条目。已核对本地与 ECS 两端的 SHA-256，均为 `44648f80c7f54ab9abcb08a50b475ac3c3044f475c707a3f6bba03a3095b0b11`。包内含代码、规则 Schema、测试、启动脚本、操作手册和测试数据的指纹，不含项目摄影原图与云端凭证。

【已证实】冷启动读图模型和蒸馏学生底座均配置为 `Qwen/Qwen3.5-9B`。生图候选为 `Qwen/Qwen-Image-2.1`，调用关闭。已蒸馏检查点为 `null`。[模型配置](../agm-tagger/configs/models.yaml)

## 本机实测

- 【已证实】M1 入口 `scripts/verify.py m1` 的 87 项单元及契约测试通过，业务包覆盖率 94.17%。12 份 JSON Schema 与 OpenAPI 的导出内容匹配交付快照。测试依赖另有一条 httpx 兼容层弃用提示，本次用例通过。
- 【已证实】Edge 实际摄入 2281 × 3096 的 `018.jpg`、查记录、再摄入去重，原片和保存副本哈希完全一致。离线准备簿额外通过 2 项浏览器测试，包含跨审片人/标签页保存、坐标、草稿往返和防覆盖。
- 【已证实】CPU 光学专项套件 28 项通过。固定的 20 张实拍底图各构造一张方向拖影和一张高斯失焦，OP-02 只答对 37/40，未达到预设 38/40。正式资产自动放行没有启用。[逐图盲判](../agm-tagger/tests/cpu_probes/reference20_motion.json)
- 【待验证】其余 9 项探针、真实 Qwen 自动打标、三审和仲裁、数据集发版、500 张压测、模型蒸馏。实拍干预试验的失败记录随包保留；生产版仍须通过余下各关。[分关验收明细](../agm-tagger/docs/交付验收记录.md)

## 上海 ECS

【已证实】在现有云终端内核对了实例编号、当前用户和系统。Ubuntu 24.04.4、2 个 vCPU、内存 3.4 GiB，检查时根盘尚余 68 GiB；系统内未发现 NVIDIA 设备。采用普通用户单机 CPU 部署。发布源码位于 `/home/ecs-user/agm-release-20261202.BNHTkG/agm-tagger`。

【已证实】该实例的系统 Python 缺少 `ensurepip`，启动脚本已通过校验过的官方 pip wheel 完成引导。系统原有包索引没有返回可用的 setuptools。需要重新安装依赖时，可在该项目目录用下列命令对当前进程选择 PyPI；它保留机器原有的 pip 配置。

```bash
cd /home/ecs-user/agm-release-20261202.BNHTkG/agm-tagger
PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple PIP_EXTRA_INDEX_URL= PIP_NO_INDEX=0 PIP_DEFAULT_TIMEOUT=45 bash scripts/deploy_cpu.sh
```

【已证实】国外源下载大文件较慢。部署时还核验了阿里镜像的 setuptools 索引，以及 botocore wheel 与 PyPI 官方公布的 SHA-256 一致。在上海实例复装时，上述命令可将 `PIP_INDEX_URL` 换为 `https://mirrors.aliyun.com/pypi/simple/`。

### 运行结果与入口

【已证实】服务以 `ecs-user` 运行，监听实例内的 `127.0.0.1:8765`。首页与 `/gold-notebook` 均返回 200。服务器实际处理了一张 960 × 800 的校准色卡，首次返回 202 和 `INGESTED`，再次提交得到 1 个重复项。重启应用服务后，用同一 SHA 查询仍返回 200 和相同尺寸。健康检查读出的角色与本页模型配置一致。

| 内容 | 服务器位置 |
| --- | --- |
| 运行区 | `/home/ecs-user/.local/state/agm-tagger-cpu` |
| 入库照片副本的来源目录 | 运行区的 `imports/` |
| 登记库、原图副本和预览 | 运行区的 `state/` |
| 服务日志与云端验收记录 | 运行区的 `logs/service.log` 和 `cloud-smoke.log` |
| 离线依赖 | 运行区的 `wheelhouse/`，32 个 wheel，共 53,305,219 字节，已逐一核对 PyPI 官方 SHA-256 |

【已证实】已将服务启动为独立进程。应用重启保留索引；ECS 整机开机自启未配置。整机重启后，进入上述发布目录执行 `bash scripts/deploy_cpu.sh start`。平时可用 `bash scripts/deploy_cpu.sh status` 检查服务。目标机需重新安装同版本依赖时，可在该目录优先复用离线包。

```bash
cd /home/ecs-user/agm-release-20261202.BNHTkG/agm-tagger
PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 PIP_FIND_LINKS="$HOME/.local/state/agm-tagger-cpu/wheelhouse" bash scripts/deploy_cpu.sh start
curl -fsS http://127.0.0.1:8765/healthz
```

**在本人电脑判图**，可直接打开 [离线人工标注页](../agm-tagger/tools/gold-notebook.html)。**要看云端入库记录**，使用[系统操作手册第五节](../agm-tagger/docs/系统操作手册.md)中的阿里云客户端端口转发，把实例的 `8765` 转到本地 `18765`。该转发是访问方式说明；本轮已实测实例内部 HTTP，未在用户电脑建立持久的云端转发。人工标注草稿保存在使用该页面的浏览器，交接时导出 JSON。
