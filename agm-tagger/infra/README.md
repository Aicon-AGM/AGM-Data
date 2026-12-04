# 单机私网基础设施操作手册

这套 Compose 用于在一台 Linux 主机上验收 M1。把一张照片放进导入目录后，API 可将原图副本和预览写入私有 MinIO 桶，摄入索引保存在单独的 API 数据卷。浏览器用一小时有效的 MinIO 签名地址取图。后续工作流使用的数据库、向量库、Imgproxy 和 Temporal 在同一私网中独立运行。

## 1. 首次启动

1. 进入含有 `compose.yaml` 和 `pyproject.toml` 的项目目录。Linux 服务器需已有 Python 3、Docker Engine、Compose v2 和 BuildKit。先看 Docker 数据目录所在盘。第一次构建会下载依赖并编译 MinIO 和 mc，镜像层、Go 构建缓存及数据卷均占用这块盘。

   ```sh
   docker version
   docker compose version
   docker_root=$(docker info --format '{{.DockerRootDir}}')
   df -h "$docker_root" .
   docker system df
   ```

2. 生成一套本机服务口令和只读输入目录。Linux 在新建 `.env` 时设置 0600。Windows 请把项目放在仅本机操作员可读的目录。再次执行脚本会保留已有口令。

   ```sh
   python3 infra/init_env.py
   ```

3. 将获准评估的图片副本放进 `imports/`。也可在 `.env` 中把 `AGM_IMPORT_HOST` 改成专门的已有绝对目录。容器挂载为 `/data/import`，只读。保持 `AGM_STYLE_VECTOR_SIZE=768`，除非首次建库时已选择了 1024 维风格编码器。

4. 从项目根目录启动，在 `ps -a` 查看每个服务的状态。`config --quiet` 只验证模型，不打印环境变量。

   ```sh
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps -a
   docker compose logs --tail=40 minio-init
   curl -fsS http://127.0.0.1:8000/healthz
   ```

   默认只启用 API、PostgreSQL、Redis、MinIO 和 Imgproxy。检查五个服务的健康状态和 minio-init 的退出码 0。需要向量库和任务编排时运行 `docker compose --profile full up -d --build`，再检查 Qdrant、Temporal 和 qdrant-init。MinIO 初始化失败时 API 会等待；可选组件的初始化结果另行查看。先查看报错服务的日志。修正配置后再执行 `docker compose up -d`。MinIO 创建私有桶，分别授予摄入服务读写和图片代理只读访问。Qdrant 会检查现有向量维度、距离和索引类型；冲突时报告具体字段供迁移核对。

5. 在本人电脑连入服务器，通过 SSH 转发 API、对象直链和图像代理。把 `your-ecs` 换成已配置的 SSH 别名。

   ```sh
   ssh -N -L 8000:127.0.0.1:8000 -L 19000:127.0.0.1:19000 -L 18081:127.0.0.1:18081 your-ecs
   ```

   本机打开 `http://127.0.0.1:8000/docs`。原图 URL 由 `127.0.0.1:19000` 签名，本机转发端口必须也为 19000；改签名后的主机名或端口会导致 403。云安全组只需现有 SSH 访问途径。

## 2. 独立验证

在服务器的项目目录执行。Temporal 和 Qdrant 的检查需要先启用 full 配置。

```sh
docker compose exec -T postgres psql -U agm -d agm -c '\dt'
docker compose exec -T redis redis-cli ping
docker compose exec -T temporal temporal operator cluster health --address 127.0.0.1:7233
docker compose exec -T temporal temporal operator namespace describe --namespace default
curl -fsS http://127.0.0.1:19000/minio/health/ready
curl -fsS http://127.0.0.1:18081/health
docker compose run --rm --no-deps qdrant-init
```

- PostgreSQL 预期可见 `workbench_tasks`、`review_verdicts`、`honeypot_gold_bank`、`reviewer_qa_stats`、`look_spec_cards` 五张空表。实际审片数据积累后行数会增加。初始化 SQL 在首次创建 PG 卷时运行，已有部署若需创建缺表，可执行 `docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U agm -d agm < infra/workbench.sql`。这个 SQL 创建缺失表，已有表的字段变更需要显式迁移。
- Redis 应返回 `PONG`，Temporal 报告集群可用、能查询 `default` 命名空间。MinIO 和 Imgproxy 的健康请求应返回 HTTP 200；MinIO 回复体可以为空。
- Qdrant 应分别报告四行 `Ready`。风格库含 5 个索引，结构库 3 个、人脸库 5 个、场景库 3 个。场景库有两个命名向量 `scene`（768 维）与 `sscd`（512 维），结构库使用 Qdrant 的 `Euclid` 距离。初始化脚本重跑不删除数据。
- 业务端到端检查使用主操作手册的导入示例。随后在本机访问 `GET /v2/assets/{asset_id}` 返回的预览签名地址，确认浏览器能读取照片。M1 的摄入索引由 SQLite 持久化；上面的 PG 表面向后续审片工作流。Iceberg 与 LakeFS 快照以及 GPU 算子需在后续里程碑验收。

## 3. 停止、重启与存储

```sh
docker compose stop
docker compose start
docker compose ps -a
```

`api-state` 保存 SQLite 索引，`minio` 保存摄影资产，`postgres` 保存 SQL 数据（包含 Temporal），`qdrant` 与 `redis` 各有自己的卷。单机迁移时，停止写入后同时备份卷、导入来源清单与私密的 `.env`，然后验证在新实例能按旧 `asset_id` 查回预览。保留 Compose 的项目名 `agm-tagger` 以沿用原卷。避免执行 `down -v` 或清理数据卷的命令。若只想再次运行某个初始化检查，请使用第 2 节的命令。SSH 转发中断后在本机重连即可。

## 4. 版本选择和验证范围

【已证实】这里固定了上游基础镜像的 manifest 摘要。MinIO 官方社区版现为只读源码归档；Dockerfile 从固定的 MinIO、mc 发行标签构建，校验两份官方源码包的 SHA-256。这是本工具的单机私网验收选型。长期维护云部署时应单独确定对象存储的维护渠道。[MinIO 官方发行说明](https://github.com/minio/minio/releases/tag/RELEASE.2025-10-15T17-29-55Z) · [项目维护状态](https://github.com/minio/minio)

【已证实】已在 Windows 使用 Docker Compose v2.40.3 解析全部服务和环回端口绑定，并在独立 Qdrant v1.16.3 实例上两次运行初始化、读回场景库双向量配置、验证维度冲突能够中止。服务安装使用的 Qdrant 与 Imgproxy 协议可查官方文档。[Qdrant 集合](https://qdrant.tech/documentation/manage-data/collections/) · [载荷索引](https://api.qdrant.tech/api-reference/indexes/create-field-index) · [Imgproxy S3 配置](https://docs.imgproxy.net/3.30.x/image_sources/amazon_s3) · [Temporal 启动脚本](https://github.com/temporalio/docker-builds/blob/main/docker/auto-setup.sh)

【已证实】另用上游历史版本 MinIO Windows 可执行文件（2025-09-07，按官方发布页校验 SHA-256）和真实 API 各启动一个临时环回服务。使用官方 mc 按部署策略初始化两次，在摄入专用账号下导入合成的 960 × 800 PNG。摄入返回 202，重投命中去重，GET 返回一小时签名地址。原图 GET 200 且字节与原文件相等，预览 GET 200 且成功解码为同尺寸 WebP，去掉签名后 GET 403。预览专用账号可以读图，写入返回 403。桶中共两份对象。检查使用随机临时凭据。这个试验覆盖 S3 应用链路，Compose 部署使用上文较新的源码版本。[Windows 验证用上游发行](https://github.com/minio/minio/releases/tag/RELEASE.2025-09-07T16-13-09Z)

【待验证】本机构建环境缺少 Docker Engine，尚待在目标主机实际构建 MinIO、启动整套服务、验证 SSH 转发下的浏览器取图与重启持久化，并测量启动时间。本阶段全部服务使用 CPU。GPU 资源与模型权重需要在后续模型验收时单独安排。
