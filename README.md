# AIStation 场站视频分析 V4.2.0

在原 V4 工程上完成 V4.1 的算法插件、图编排和多路复用，以及 V4.2 的资产管理、升级回滚、跨相机关联和多模态复核。当前交付后端与开发工具，未开发 UI。实时路径由 C++20、CUDA、DeepStream 9.2 和 TensorRT 10.16 组成。Python 负责模型离线构建、图编译、任务管理、事件查询和按需启动的多模态复核。原工程和原服务可以继续独立运行。

**适用范围为工程验证。** 工程测试使用 SDK 样片、程序生成的仪表视频和本机隔离 RTSP 摄像头。尚未取得真实燃气场站的盲测结论。所有演示使用测试空间，任何结果都不直接触发设备操作。

[V4.2 验收报告](docs/V4.2验收报告.md) · [开发与发布](docs/V4.2开发与发布.md) · [插件 SDK](sdk/README.md) · [四场景模板](profiles/catalog/area.yaml)

[直接查看仪表回放](reports/仪表回放.html) · [V4 初版基线](docs/实测与验收.md) · [多路动态发布](docs/多路发布.md) · [交给 Grok 的任务书](docs/Grok接手与模型开发.md)

## 从源码包开始

解压后进入 `aistation-video-analytics-v4`，执行 `sha256sum -c SHA256SUMS.txt` 校验交付内容。源码包无需原项目，可以在准备好 SDK 和依赖的服务器上依次执行 `./station deps`、`./station check`、`./station demo`。默认编译目标为 SM 86，其他机型先按[部署与运维](docs/部署与运维.md)配置。包内提供模型配方、校验摘要和构建脚本。模型权重、TensorRT 引擎、私有 SDK、NVIDIA 样片与运行时令牌均不随包分发。

## 在当前工作站试用

```bash
cd /workspace/视频分析/aistation-video-analytics-v4
./station probe
./station demo
./station tool gate_demo
./station tool fleet_demo
./station tool area_demo
```

- `probe` 输出本机 GPU、SDK、发现的插件与算子。发现插件仅代表安装可用。实际挂载由执行图决定。
- `demo` 创建 10 秒合成仪表视频，通过专用临时目录、随机回环端口和真实 GPU 节点跑完一轮。第 2 秒压力越限，第 3、4 秒压力表被遮挡，第 4 秒数显小数点缺失，第 5.5 秒确认灯态变化，第 7 秒压力告警恢复。
- `tool gate_demo` 使用 SDK 自带的 H.265 样片和本地已构建的四个引擎，运行 18 条业务绑定。样片是普通道路视频，业务区为演示几何。告警数量只用于检查链路。
- `tool fleet_demo` 在两个独立回环 RTSP 源上执行单路启动、增加一路、单独调整西门的规则并回滚，核对东门会话和跟踪图连续性。使用本机 YOLOX-S 引擎。
- `tool area_demo` 在独立临时目录注册 7 项资产，执行区域内人员逗留、压力、指示灯、液位的联合判断，并核对首报、复核队列和历史版本。依赖 SDK 样片、YOLOX-S 1.0.0 和已编译的示例插件。可加 `--out output/area.json` 保存摘要。
- 前三个演示都在 `output/` 新建时间目录，留下结果和证据，结束后自动关闭各自的进程。它们不会读取生产源或请求外部 VLM。

本机私有工具链路径记录在 `.local/sdk-root`，本机引擎位于 `state/artifacts/`。二者不进入源码交接包。其他机器请从[部署与运维](docs/部署与运维.md)开始。新 GPU 上需按目标机重建引擎。

## 持续运行 V4

首次使用时，在工程目录执行下列命令。已有凭据时跳过初始化。

```bash
./station cli init
./station start
```

默认只监听本机 `127.0.0.1:18942`，按 Ctrl+C 有序退出。在另一终端中使用同一工程目录。

```bash
./station cli capabilities
./station cli engines --verify
./station cli graphs
```

初次启动没有预置现场任务。可按[部署与运维](docs/部署与运维.md)注册自己的授权文件或 RTSP 引用。命令行从本地私有文件读取令牌。启动真实摄像头、生产发布、外部多模态服务均需要显式配置。

## 代码导航

| 目录 | 责任 |
| --- | --- |
| [native/src/pipeline.cpp](native/src/pipeline.cpp) | NVDEC、NVMM、多路批处理、跟踪器、压缩环形缓存、断流和停机 |
| [native/include/ais/ingress.hpp](native/include/ais/ingress.hpp) · [native/src/stages.cpp](native/src/stages.cpp) | 逐帧身份、按需张量批次、结果核对、低频点位与证据 |
| [native/kernels/vision.cu](native/kernels/vision.cu) · [native/src/specialist.cpp](native/src/specialist.cpp) | GPU 预处理、目标级联裁剪、姿态、检测、分类及 OCR |
| [native/src/operators.cpp](native/src/operators.cpp) · [native/src/rules.cpp](native/src/rules.cpp) | 对象与行为算子、时间窗、告警状态、计数、步骤、表计异常 |
| [native/src/instrument.cpp](native/src/instrument.cpp) | 表盘、数显、灯态、可见阀位、画质与对位检查 |
| [sdk](sdk/README.md) · [plugins](plugins) · [原生执行器](native/src/extension.cpp) | 测量与行为扩展、受控进程、故障隔离 |
| [control/aistation](control/aistation) | 管理 API、图编译、资产注册、发布、回滚、关联、历史、复核 |
| [profiles/catalog](profiles/catalog) | 单机位与多机位模板实例、模型构建、复核策略、灰度计划 |
| [contracts](contracts) | 私有 gRPC、存储结构及自动导出的 [OpenAPI](contracts/generated/openapi.json) 和 [图定义](contracts/generated/graph.schema.json) |
| [profiles](profiles) · [tools](tools) · [tests](tests) | 模型配方、可组合业务配置、标定与回放、工程和硬件回归 |

## 后续开发和验收

1. 先读[架构与边界](docs/架构与边界.md)，了解每帧身份、模型共享、热更新、仪表状态和故障语义。
2. 复跑[V4.2 验收报告](docs/V4.2验收报告.md)中的命令，保留同一设备上的基线。
3. 将[下一阶段任务书](docs/Grok接手与模型开发.md)交给 Grok。第一优先级是场站专项模型、标定资料与真实负样本。新的业务组合优先写配置，复用既有模型调用和跟踪域。

```bash
./station lint
./station check
./station sanitize
./station pytest -q -m "gpu or live"
./station tool schemas --check
./station tool verify_v42 --help
```

使用 `./station cli fleet` 合并各机位的单路配置。发布前用 `validate` 查看受影响的机位和规则。实时运行时加 `--in-place` 可以禁止重建图。详见[多路动态发布](docs/多路发布.md)。

`check` 包含 CPU 规则回放和原生单元测试。硬件测试另选 `gpu`、`live`。原始模型投影测试需要私有 ONNX 清单，完整说明见运维文档。
