# AIStation 原生插件 SDK

`ais-extension/1` 用于可信的本机扩展。先决定工作内容，按下表选择入口。核心解码和 GPU 推理管线不依赖场景名称。

| 开发目标 | 推荐入口 | 实例 |
| --- | --- | --- |
| 已支持的模型协议，新增类别、权重或部署精度 | 注册模型，给模板能力槽绑定具体版本 | [安全帽构建清单](../profiles/catalog/ppe-build.yaml) |
| 使用已有条件组合新行为 | 注册数据定义的行为，编译成类型化规则图 | [区域逗留](../profiles/catalog/dwell.yaml) |
| 现有算子无法表达的姿态或时序 | `track` 或 `scene` → `predicate` 的原生插件 | [双手举高](../plugins/hands/plugin.cpp) |
| 新表型或固定点位外观 | `rgb` → `measurement` 或 `state` 的原生插件 | [蓝色液柱](../plugins/level/plugin.cpp) |
| 新解码器、张量形状、GPU 内存布局 | 增加引擎适配器及原生执行路径，提交 CPU 对照与 GPU 测试 | [推理协议](../control/aistation/models.py) |

插件使用 CPU 处理有界元数据或已透视校正的小图。目标检测、动态 ROI 组批、姿态、分类和 OCR 继续走 DeepStream 或常驻 TensorRT 上下文。不要在插件自行拉流、保存图像指针、装载 Python 或重复启动整帧模型。

## 编译并检查

工程根目录的 `./station build` 会编译执行器和两个示例，产物在 `build/ais-extension` 及 `build/plugins/`。SDK 只依赖 [ais_plugin.h](ais_plugin.h) 中的 C 接口。两个示例用 C++17 和 nlohmann-json 实现，也可单独编译。

```bash
./station plugins
# 目录为 build-plugins/，不需要编译 DeepStream 主节点
# 自有构建环境也可直接调用
cmake -S plugins -B build-examples -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-examples --parallel 2
```

第二组命令需要系统可发现的编译器、CMake、Ninja 和 nlohmann-json。使用工程私有工具链时只需第一条命令。自建插件可在独立仓库中生成 `.so`，安装与运行仍需要已编译的 `ais-extension`。两种构建方式的二进制摘要可能不同，安装清单应绑定实际交付文件。

## 注册与调用

以下为本地自编示例的隔离测试。使用现有模型服务时要选择对应的 `AIS_HOME` 和租户。外部交付的二进制须用独立审核取得的摘要核对来源。

```bash
mkdir -p output
export AIS_HOME="$(mktemp -d "$PWD/output/sdk-demo-XXXXXXXX")"
lib=build-plugins/level.so
digest="$(sha256sum "$lib" | cut -d' ' -f1)"
./station cli install-plugin plugins/level/manifest.yaml "$lib" --sha256 "$digest"
./station cli catalog --kind plugin
```

`--sha256` 核对动态库字节，返回值中的 `digest` 标识完整注册清单。两者用途不同。安装结果为草稿。按[开发与发布](../docs/V4.2开发与发布.md)推进到已验证、已发布，图中只引用固定 ID 与版本。升级插件时同时修改二进制自描述与清单版本。一个版本不可覆盖。

行为插件接在跟踪对象的下游。下面的 `people` 为已跟踪人员，`pose` 为对人员框运行的 SimCC 模型位置。点位插件的完整定义见[四场景模板](../profiles/catalog/area.yaml)的 `LI-201`。

```yaml
- id: raised
  op: extension
  deps: [people]
  pose: pose
  call:
    plugin: {id: pose.hands-up, version: 1.0.0}
    params: {confidence: 0.55, frames: 3}
```

## 二进制协议

导出 `ais_describe_v1` 和 `ais_process_v1`，使用 C 链接。宿主拥有所有缓冲区，调用结束前写入完整结果，禁止保留指针。描述函数返回静态、以零结尾的 UTF-8 JSON，最多 4096 字节。字段必须精确匹配清单。

```json
{"abi":"ais-extension/1","id":"pose.hands-up","version":"1.0.0","input":"track","output":"predicate"}
```

`ais_process_v1` 按传入长度读取 JSON，成功返回 0。把 UTF-8 结果写入输出缓冲区，设置实际字节数 `*used`，不含字符串结束符。超出容量或内部执行出错返回非零。正常拒读和无法判定应返回成功并显式给出未知。

### 行为端口

- 元数据含 `frame`、`params` 和 `items`。每项有 `key`、`memory`、`facts`，轨迹还可含 `object`。只处理上游明确命中的主体。需要姿态时在清单声明 `requires_pose: true`，图中引用姿态位置。示例读取 COCO 17 个关键点的横坐标、纵坐标和置信度。
- 每个输入键必须恰好返回一次。每项 `match` 为 true、false 或 null，分别表示命中、未命中、未知。可选 `facts` 与 `memory` 都是单项最多 4096 字节的对象。宿主按业务绑定和主体维护状态，时间间断、会话切换和未知输入会使连续计数失效。插件禁止用全局可变变量混存不同相机或人员的状态。
- 示例结果如下，键值取自实际请求。

```json
{"items":[{"key":"t7","match":true,"facts":{"raised":true},"memory":{"hits":3}}]}
```

### 点位端口

JSON 中提供 `width`、`height`、`params`，像素在 `rgb` 指针中，RGB8 三通道连续排列，字节数为宽乘高乘三。校正尺寸宽 32 到 1024，高 24 到 1024。插件只返回观测值，点位配置负责单位、倍率、量程与标定身份。示例液柱只测蓝色试验柱的非空非满状态，无法识别的图块须拒读。

| 语义 | 示例响应 |
| --- | --- |
| 合法读数 | `{"valid":true,"value":75.0,"confidence":0.97}` |
| 合法状态 | `{"valid":true,"state":"GREEN"}` |
| 观测不可用 | `{"valid":false}` |

## 性能、故障与信任边界

每个执行计划最多 16 个不同的扩展实现。同一实现复用已启动的独立进程。每次调用有同步等待预算，默认 25 ms，可设 1 到 250 ms，多个插件的预算会累积。每批主体默认上限 64，可设 1 到 128。请求的 JSON 上限 1 MiB，图块上限 3 MiB，响应上限 256 KiB。常规构建的进程虚拟地址空间上限 512 MiB。

发布前校验库摘要、清单、ABI、端口、姿态依赖和参数。运行中超时、崩溃、重复或缺失主体、非法响应会停用本计划内的该进程，相关输出未知或拒读。其他规则继续，重新发布健康计划恢复该插件。查看图指标 `analysis.rules.extensions` 中的 `calls`、`failures` 和 `skipped` 以及 `/v4/metrics`。进程限制用于隔离意外故障，未提供面向不受信代码的安全沙箱。摘要校验不证明作者身份。只安装已审查的本地代码。

提交新插件时附带清单、稳定接口、成功与拒读样例、参数边界、连续与断续序列、超时与非法返回测试。先运行 `./station pytest -q tests/test_extensions.py`，再用实际机位数据验证准确率、最坏延时和过载退化。
