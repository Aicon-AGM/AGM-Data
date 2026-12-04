# Ubuntu 单机 CPU 启动

适用于已解压交付包、具备普通用户 Shell 的 Ubuntu 24.04 主机。此配置启动摄影资产入库首页、SQLite 登记库和本地图片副本。持续运行进程只监听 `127.0.0.1`，无需 Docker 或 GPU。

## 首次启动

在服务器终端切换到解压后的项目目录，确认当前层能看到 `pyproject.toml`、`constraints.txt` 和 `scripts/`。选择自己拥有、与源码分开的目录作为运行目录。首次使用时，该目录应为空或尚未创建。

```bash
export AGM_HOME="$HOME/.local/state/agm-tagger-cpu"
export AGM_PORT=8765
bash scripts/deploy_cpu.sh
```

脚本创建独立的 `.venv`，执行 `pip install -c constraints.txt .`，随后验证服务持有监听端口并读取 `/healthz`。成功时显示 `Healthy PID … at http://127.0.0.1:8765/`、输入目录和日志路径。首次安装需要访问包索引或预先配置的内部软件源。后续以同一目录启动相同代码会复用安装。

若提示缺少合适的 Python，选择可用的 3.11–3.13 解释器，例如 `export AGM_PYTHON=/usr/bin/python3.12`。已装 `uv` 的用户也可执行 `uv python install 3.12` 后重试。对有 `venv`、无 `ensurepip` 的 Ubuntu，脚本会从 PyPI 获取 `pip-25.3-py3-none-any.whl`，核对文件 SHA-256 后在虚拟环境内安装。如果目标机无法访问 PyPI，在可联网电脑下载同一 wheel，通过 SSH 上传，设置 `export AGM_PIP_WHEEL=/绝对路径/pip-25.3-py3-none-any.whl` 再执行脚本。该 wheel 的预期 SHA-256 为 `9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd`。[PyPI 官方文件页](https://pypi.org/project/pip/25.3/#files)

## 从自己电脑打开

在自己电脑上的第二个终端建立隧道。将 `USER`、`ECS_HOST` 替换为实际 SSH 系统用户和 ECS 地址。如 SSH 端口并非 22，在命令中加入 `-p 实际端口`。

```powershell
ssh -N -L 18765:127.0.0.1:8765 USER@ECS_HOST
```

保持隧道窗口打开，浏览器访问 [本机转发的入库首页](http://127.0.0.1:18765/)。首次练习用的色卡可以在服务器项目目录生成。

```bash
AGM_IMPORT_ROOT="$AGM_HOME/imports" "$AGM_HOME/.venv/bin/python" scripts/prepare_demo.py
```

在网页中填写图像路径 `training-card/test-chart.png`、批次 `demo-calibration` 和来源 `synthetic_calibration`。然后按 [人工打标操作手册](人工打标操作手册.md) 核对入库结果。

## 平常维护

在项目目录执行。若自定义了 `AGM_HOME` 或端口，新 SSH 窗口须设置同样的值。

```bash
bash scripts/deploy_cpu.sh status
tail -n 40 "$AGM_HOME/logs/service.log"
bash scripts/deploy_cpu.sh stop
bash scripts/deploy_cpu.sh start
```

- **保存位置。** `$AGM_HOME/imports` 放输入图片。`$AGM_HOME/state` 存放数据库、原图副本和预览图。日志在 `$AGM_HOME/logs/service.log`。
- **断开和重连。** 服务以独立进程会话启动。可以断开启动时的 SSH 会话；使用网页时保留或重建端口转发隧道。ECS 重启后重新执行启动脚本。如主机策略会在注销时清理用户进程，可用 `status` 检查并由运维配置常驻服务。
- **换版本。** 新包解压到其他源码目录，保留原有 `AGM_HOME`，从新包运行 `bash scripts/deploy_cpu.sh restart`。该命令会短暂中断当前服务，请在没有入库任务时使用。
- **端口已占用。** 使用 `export AGM_PORT=8766` 并重新启动，SSH 隧道中的目标端口也改为 8766。停止操作核对进程身份，仅向记录且仍匹配的服务发送正常终止信号。
- **范围。** 本配置通过本地文件查询资产，签名图片链接需要 MinIO 模式。黄金题准备簿在审片员自己的电脑离线打开。单机启动成功只验收 CPU 访问链路。
