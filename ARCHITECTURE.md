# Panda CLI 与连续仿真的运行设计

本设计面向 OrganizeIt 的 image-goal 实验。每次运行由一个独立的 runner 管理一个仿真世界、共享相机和一个 Codex 会话。一个 run 对应一次 rollout。物理时间从初始帧开始按墙钟的 1 倍推进，直到 runner 显式结束这一轮。Astra 推理、写代码、等图片或遇到模型重试期间，物体仍然会滑动、下落，机械臂仍在执行轨迹或保持上一个目标。

**回放以连续录像为主线。** 视频、动作、观测、Codex 调用共用一个时间原点。看第 12 秒时，可以直接查到当时在执行哪条命令、最近一张照片是什么时候拍的、Agent 是否已请求查看。默认不保存逐物理步的全场景真值，也无需重演物理引擎。

**当前状态**　现有入口通过 MCP 控制机器人。运行时持续录制，结束后自动生成英文 2× 回放。下面的短命令 CLI 和 app-server 仍是规划。查看与导出旧录像独立于动作控制和仿真。

### 当前实验基线

本机使用 Python 3.11.14、Codex CLI 0.177.4、MCP 1.30.0、PyAV 15.1.0 和 SAPIEN 3.0.2。当前任务固定为 `oi_0243`。Git 只保存框架、回放页面和文档。迁移机器时还需准备以下依赖。

- OrganizeIt 位于 `/home/hjs/Projects/open-source-repo/OrganizeIt`，本次验证使用提交 `f963d95`。该项目的本地配置指定数据集位置。当前项目的 Python 虚拟环境通过 `organizeit.pth` 复用其 Python 3.11 环境中的依赖。
- Panda 模型位于 `/home/hjs/miniconda3/envs/teleoperate/lib/python3.10/site-packages/mani_skill/assets/robots/panda/panda_v3.urdf`。迁移时一并保留模型引用的网格资源。
- 仿真需要可用的图形驱动。执行 Agent 命令需要第 2 节所列的 Linux 隔离能力。录像、轨迹、模型凭据及宿主机电源设置均不随 Git 提交保存。

先用下列命令单独检查场景和相机。成功时终端会打印起始图和目标图的绝对路径。

```sh
/home/hjs/Projects/image_goal_agentic/.venv/bin/python -B /home/hjs/Projects/image_goal_agentic/task.py
```

### 使用回放

启动本机只读网页。此命令只使用 Python 标准库。浏览器打开 http://127.0.0.1:8765/ ，切换实验后可以点事件跳转、查看大图、改变播放速度或下载带英文面板的 MP4。网页默认按 2× 播放原始录像，时间轴按实验秒数标记。空格切换播放，左右方向键快退或快进 5 秒。地址参数 `run` 选择目录名，`t` 选择实验秒数。

```sh
/usr/bin/python3 -ISB /home/hjs/Projects/image_goal_agentic/replay.py serve --port 8765
```

网页只列出项目 `output` 下含 `video/replay/index.json` 的实验。新实验导出结束后刷新网页即可。服务只对回环地址开放，按白名单提供索引、原始录像、导出的 MP4、起始图、目标图和查看过的图片。没有机器人控制、Shell、原始 trace 或目录浏览接口。

运行新实验。项目虚拟环境里的录制器使用 PyAV 15.1.0。导出需要 FFmpeg、ffprobe、libass 和 DejaVu 字体。原来的图对生成命令保持不变。

```sh
/home/hjs/Projects/image_goal_agentic/.venv/bin/python -B /home/hjs/Projects/image_goal_agentic/task.py --codex
```

长任务可在上述命令末尾加 `--detach`。完成隔离预检与初始图对生成后，终端会打印本轮的用户级 systemd 服务名和日志绝对路径。此时可以关闭启动终端，服务继续管理本轮的 Codex、物理进程和录像。用 `systemctl --user status <服务名>` 查看运行状态。服务退出后查看本轮的 `trace/runner.log`、`trace/exit.json` 和回放文件。该模式依赖用户会话，无法抵御主机重启或用户服务管理器停止。

从已有录像和日志重新生成回放。只需系统 Python、FFmpeg 和字体，无需导入 SAPIEN、PyAV、模型客户端或加载任务。原始录像和旧的中文视频保持不变。

```sh
/usr/bin/python3 -ISB /home/hjs/Projects/image_goal_agentic/replay.py build /home/hjs/Projects/image_goal_agentic/output/261214-180923-oi_0243-codex
```

- `video/scene.mp4` 是 960 × 720 的原始录像。`video/frames.jsonl` 保存微秒 PTS、tick、时钟和实测夹爪开度。旧版记录缺开度时，导出从旧关节记录中读出两个指关节的值。
- `trace/codex.jsonl`、`trace/panda.jsonl` 和 `trace/exit.json` 用于合并工具、消息和运动事件。录像进程在本轮中通过临时文件 `trace/frames.pending` 接收物理快照，录制完成后删除。回放不用该文件。
- `video/replay/index.json` 保存网页时间线，`video/replay/2x.mp4` 是 1080p、50 fps 英文导出，结尾定格 5 秒。视频会对长消息截短，网页保留公开发言全文。默认提示要求 Codex 用英文更新进度，回放保留日志原文。
- 网页按记录的单调时间对齐事件，绝对时间显示为浏览器当地时间。MP4 使用导出机器的当地时间。视频侧栏的 View 表示显式看图调用，Observation 表示相机存档。Finished 只表示进程正常结束。

## 1　进程和数据流

```text
runner
  ├─ Codex app-server ── run(cmd) ── 隔离 Shell ── panda CLI ──┐
  │                  └─ view_image(path) ◀────────── obs/      │
  ├─ SAPIEN 物理进程 250 Hz  ◀────────── 本轮私有 RPC ──────┘
  │    └─ 每 10 tick 采样 ── 960×720 RGB
  │                         ├─ 最新帧缓冲 ── obs/*.png + 同帧的公开状态
  │                         └─ H.264 编码 ── video/scene.mp4 + frames.jsonl
  └─ 收集全程事件 ──────────────────── trace/events.jsonl
```

- **runner** 是唯一的生命周期管理者。它分配 run ID、启动子进程、管理超时、记录事件、封存结果。每轮独立启动，没有全局服务、共享会话、固定 TCP 端口或指向“最新一轮”的控制入口。
- **物理进程**独占可推进的 SAPIEN 场景和控制状态。CLI 退出、超时、Agent 等待，都不改变这个进程的时钟。任意多个查询可以读取快照，所有运动按同一序列提交。
- **录像与观测**共用一台相机。运行期间，物理进程每 10 tick 发送一次快照。录制进程在送入 H.264 编码器前发布最新 RGB、tick 和采样时间。相机缓冲位于本轮私有的 `trace/latest.rgb`，以 mmap 共享，正常结束后删除。互斥范围仅覆盖像素和帧头的复制。图片请求不会触发渲染，也无需读取 MP4。
- **Codex** 通过受控的 Shell 运行普通命令和用户脚本，通过看图工具取回图像。机器人能力全部由一个轻量的 `panda` 可执行文件提供。无需为每条机器人指令注册一个模型工具。Skill 只描述单位、反馈和用法，不携带本题答案或演示。

## 2　目录和权限

建议把正式运行集中在 `/home/hjs/Projects/image_goal_agentic/rollouts/`，临时探针继续使用项目约定的 `output/yymmdd-hhmmss-<name>/`。下图使用相对于项目根的规划目录。

```text
sim/                       物理、相机与控制，跨轮复用
tasks/                     OrganizeIt 适配与独立评分，原始数据留在原位置
agent/                     panda 客户端与 SKILL.md 模板，跨轮复用
run.py                     入口和进程管理
rollouts/<UTC时间>-<随机后缀>/
  manifest.json            任务引用与哈希、版本、种子、时钟、模型、限制
  work/                    Agent 的全部可编辑文件、脚本和临时文件
  obs/                     start.png、goal.png、逐次观测 PNG 和公开状态
  video/
    scene.mp4              从 tick 0 到终点的连续录像，仅供回放
    frames.jsonl           每帧 PTS、采样时间、对应 tick 和完整性标记
  trace/
    events.jsonl           单一时间线，串起其他文件
    codex.jsonl            Codex 可观察的请求、事件和工具结果
    commands/              每次 Shell 的命令、stdout、stderr、退出码
    logs/                  各进程带时间的诊断日志
  private/                 运行参数快照、评分数据、临时 IPC 和隔离的会话目录
  result.json              终止原因、最终 tick、完整性和可选评分
```

**当前实现。** 使用 `/home/hjs/Projects/image_goal_agentic/.venv/bin/python -B /home/hjs/Projects/image_goal_agentic/task.py --codex` 启动新一轮。运行目录暂时仍在项目的 `output` 下。只渲染图对的模式保持原有布局。工作区中的脚本由受限进程执行，可信进程不执行其中的文件。

| 内容 | Agent 权限 |
|---|---|
| 本轮 work | Shell 的当前目录、HOME 和 TMPDIR。允许创建、读取、编辑、移动和删除普通文件 |
| 本轮 obs | 只读。Shell 通过 `$OBS` 取得绝对路径。可把图片复制到 work 后处理 |
| 本轮 trace、私有文件、其他 run、宿主家目录、模拟器和任务源码、数据集 | 不能读取内容、枚举目录或编辑文件 |
| 系统运行时 | 只读及执行 `/usr/bin` 和 `/usr/lib`，可读动态库缓存，允许使用 `/dev/null` |

权限分三处实施，详见 `/home/hjs/Projects/image_goal_agentic/sandbox.py`。

1. 关闭 Codex 原生的 Shell、看图、应用、插件、搜索和多 Agent 工具。由可信的 Panda 服务暴露 `run(cmd)` 与 `view_image(path)`。现有机械臂工具继续走 MCP。工作区不能修改启动参数、服务进程、观测原图或宿主日志。
2. 通过用户级 systemd 为每次 `run` 建立独立的临时服务。Linux Landlock 路径规则限制普通文件的内容访问和目录枚举，seccomp 系统调用白名单限制联网、宿主 IPC 及 chmod、utime 等路径元数据修改。限制由子进程继承。每条命令 30 秒、1 GiB 内存、32 个任务、单文件 64 MiB，返回至多 64 KiB 合并输出。服务结束时回收后台进程。启动前验证真实命令能写 work 和读 obs，每次执行用户命令前检查关键拒绝规则。隔离失败时直接报错，绝不切回宿主 Shell。参见 [Landlock 权限范围](https://docs.kernel.org/userspace-api/landlock.html) 和 [systemd 系统调用过滤](https://man7.org/linux/man-pages/man5/systemd.exec.5.html)。
3. `view_image` 只接受 work 相对路径或本轮 work、obs 下的绝对路径。逐级使用目录文件描述符和 `O_NOFOLLOW` 打开，拒绝 `..`、符号链接、多重硬链接和特殊文件。仅接受不超过 16 MiB 的 PNG，直接返回图像内容。

**适用边界。** 当前执行器依赖本机 Linux x86-64、Landlock ABI ≥ 6、用户 systemd 和系统 Python 3。保持 Ubuntu AppArmor 设置不变。Landlock 不隐藏文件系统命名空间，已知外部路径的存在性、大小等部分 stat 元数据仍可能可见。为防止改写工作区外的元数据，chmod、显式更新时间等操作在 work 中同样受限。内容编辑可使用重定向和 Python 文件 API。限制单个文件大小不等于工作区总容量配额。

只安装一套仿真依赖，每轮新建空工作区。后续接入短命令 CLI 时，由可信端为调用预先建立仅限本轮的通信通道，禁止给不可信 Shell 放开任意 Unix socket 连接权限。只有 runner 能结束整轮、切换任务或评分。

## 3　Agent 看到的 CLI

以下是规划中的命令。以桌面中心为原点，x 向右，y 向远处，z 向上。距离和指尖间距用米，J1–J7 和 yaw 统一用弧度。相对原 MCP 的 yaw 角度制，这是一项显式变化。工具帮助、Skill 和示例须同步更新。位置默认指两指指尖中心 TCP。

| 命令 | 语义 | 默认输出 |
|---|---|---|
| `panda look` | 读取相机已发布的最新完整帧 | 实测状态、tick、观测时间、图片绝对路径 |
| `panda goal` | 重新取固定目标图，不接触当前世界 | 目标图路径与 ID |
| `panda s` | 读取最新已完成的 tick，不拍照 | q、TCP、实际夹爪宽度 g、接触、当前动作和误差 |
| `panda q J1 … J7 [-g G] [-t SEC] [--async]` | 绝对关节目标，省略夹爪则维持夹爪目标 | 默认等稳定，返回同帧实测状态和图片路径 |
| `panda q -g G` | 只改变夹爪目标，保持手臂目标 | 同上 |
| `panda home` | 平滑回到 Panda 的 HOME，保留夹爪目标 | 同上 |
| `panda hold` | 下一 tick 取消当前轨迹，主动保持最新实测姿态 | 返回被取消的动作 ID、保持状态及 tick，不等待拍照 |
| `panda fk J1 … J7` | 正解，纯计算 | TCP xyz 与四元数 wxyz |
| `panda ik X Y Z YAW [--seed J1 … J7]` | 夹爪朝下的逆解，纯计算 | q、解的状态与残差，失败给原因 |

- `q` 没有关节角也没有 `-g` 时拒绝。非法、非有限或越限目标在更改运动状态前失败。FK/IK 只使用机器人模型和坐标定义，不读物体真值，不执行运动。V1 保留 IK 后由 Agent 选择是否下发 q 的决策。无物体 ID、深度查询、吸附、pick/place 宏。
- 命令行进程只依赖标准库，通过本轮私有 RPC 发一条有大小限制的 JSON 请求。每次 Shell 的通道由 runner 绑定到该次 `call_id`，同一脚本可以发出多条命令。服务端分配 `request_id` 和 `action_id`，拒绝历史运行的通道、未知操作和客户端自行指定的文件路径。禁止外部参数选择场景、资产、保存位置和回放状态。
- 后台先回复 `accepted`。默认客户端等待动作稳定，再等带相同 tick 的图像发布。等待者在控制循环之外，允许期间查询、看图和 hold。`--async` 只返回接收回执和动作 ID，此时目标值不能标成实测值。
- V1 每次只执行一个运动。运动中收到新的 q/home 明确报 `busy`，需要中断时用 hold。等待超时仅结束等待，返回当前动作 ID 与 `still_active`。状态未知或图片失败时不自动重发运动。相同请求 ID 的重试只查已有结果。
- `settled` 需要轨迹走完、关节误差和速度持续达标。阈值及夹爪单独的稳定判定用 Panda 的测量数据标定，随 manifest 记录。夹爪实际宽度、目标宽度和接触分开返回。稳定不代表抓住物体或任务成功。
- 默认 stdout 为单条紧凑 JSON。实际状态带 `tick` 和 `sample_wall_ns`，动作含 `action_id`，图片含 `obs_id` 和沙箱绝对路径。失败用非零退出码和可解析的错误。静态限位与完整精度可用 `--full` 查看。模型自己决定何时调用 `view_image`，获得路径不会自动附图。

规划中的交互示意，坐标只用于说明接口。

```text
run("panda ik 0.15 0.10 0.38 -0.524")  → 解与残差
run("panda q -g 0.04")                 → 动作回执、实测状态、<本轮绝对路径>/obs/o0007.png
view_image("<本轮绝对路径>/obs/o0007.png")           → 图像内容
run("panda s")                         → 此刻的新状态，tick 已继续前进
```

## 4　让仿真一直走

1. 准备阶段独立渲染 goal。物理进程只从初始布局建场，预热录像相机，编码器就绪。目标布局只用于离线制图和评分。初始布局稳定后锁定 tick 0，记下 UTC 与单调时钟起点，让视频第 0 帧和 start 使用同一份快照。初始提示附上 start 与 goal，两次附图都要入日志。从此刻开始，即使 start 仍在编码、模型还没发出第一次请求，也继续推进。
2. 物理步长固定为 4 ms。第 n 步的计划时刻为 `origin_mono_ns + n × 4,000,000`。按绝对截止时间调度，逐 tick 读取已提交的指令、插值、施加驱动、推进 PhysX、采样并发布状态。无新命令时继续保持目标和夹爪驱动。不得在 CLI 调用中手动跑完一段物理步数。
3. 记录实际进度、调度延迟和落后步数。短暂落后时按顺序追赶，限制每批追赶量，保证 hold 可以及时生效。禁止跳步、放大 dt 或隐去过载。持续超出预先登记的容差，标记时序无效并保存最后状态。多轮共用 GPU 时也要报告各轮的实际实时率。
4. 渲染端接收带 tick 的不可变快照。一次 `look` 或动作后反馈的 q、TCP、接触、图像必须来自同一个 tick。记录 `sampled`、`ready` 和 `returned`。目标图只渲染一次。渲染队列有界，满时明确报忙。已受理的观测不能偷偷改用更晚的帧。写完 PNG 和元数据后原子发布。日志、磁盘 I/O、PNG 编码与模型请求均不占用物理循环的锁。
5. 运动已执行但渲染失败时，返回原 action ID、实测状态及明确的图像错误。Agent 能单独重取观测。推理超时或一个 Shell 命令结束不应隐式调用 hold、home 或重置世界。

**运行终点**　一个 run 可包含多个模型轮次。runner 在明确的任务终止、用户终止、配置的总墙钟预算耗尽或不可恢复故障时结束。正常结束时拒绝新动作，记录终点 tick 和在途运动，采集终点状态和最终图，停止推进后排空录像队列、封装视频、校验帧索引、收尾日志、评分和写结果。不得为得到更好终态而隐式等待异步动作、回零或补发命令。空闲时不设隐含的推理暂停。runner 意外退出时子进程随之回收，缺少完成标记的 run 视为中断，保留可用记录。

## 5　连续录像与共用时钟

**录像在整轮中一直开启。** 初始规格为同视角 960×720、H.264、目标 25 fps。每 10 个物理 tick 取一份快照。初始图对、主动观测与动作回调均为同视角 960×720 RGB。Agent 不能读取回放视频。录像对齐到采样时间，即使编码晚了半秒，视频中的动作也保持原时间。

当前 MCP 的 `observe` 立即复制已发布的最新完整帧。两次请求之间没有新帧时，可以返回相同的 tick。动作结束时记录最早可接受的 tick，若相机仍在处理动作结束前的画面，回调等待缓冲更新。机器人最近两秒的公开状态按 tick 缓存，动作反馈图与状态来自同一次采样。相机等待超过两秒或对应状态过期时，工具显式报错。动作回调的 `step` 标识实际动作，`sampled_tick` 与帧索引的 `tick` 对应。回放按动作编号关联工具调用，避免 Codex 标准输出延迟造成错配。旧记录按照串行执行顺序匹配。

新记录的 `video/replay/index.json` 包含 `timing_ms`。各字段给出次数、中位数和最大值。空组为 null。

| 字段 | 毫秒数的含义 |
|---|---|
| `frame_interval` | 相邻录像采样的实际间隔，标称 40 ms |
| `camera_publish` | 物理采样到 RGB 缓冲区发布的耗时 |
| `image_age` | 物理采样到观测 PNG 可用的时间差，包含相机发布延迟 |
| `observe` | 主动观测从请求到 PNG 可用的耗时 |
| `motion_feedback` | 动作结束后请求图像到 PNG 可用的耗时，包括等待符合条件的帧 |

这些本机计时均不包含网络传输和模型推理。即使读取缓冲很快，采集端积压时最新帧也可能落后。

```text
t_us       = round((event_mono_ns - origin_mono_ns) / 1000)
frame.pts  = round((sample_mono_ns - origin_mono_ns) / 1000)
time_base  = 1 / 1,000,000 秒
```

每帧的 frame_id、tick、wall_ns、mono_ns、pts_us 和编码完成时间写入帧索引。原始 UTC 时间与 t_us 并存。序号只标识帧，回放按实际 PTS 排序和定位。用 `ffprobe` 逐帧比对封装结果。播放器选择 PTS 不晚于查询时刻的最后一帧，同时列出该时刻前后的事件。任意两个视频帧之间可能有多个事件，必须保留原始事件时刻，不能把事件量化到帧号。

录像使用有界队列和短 GOP，分段落盘，结束后无损拼接并检查全局 PTS。若队列满，物理进程继续推进，显式标记缺失的 tick 和时段，下一帧仍使用原始采样时间，保留这段时间的长度。出现漏帧或编码异常时录像标为不完整，不能作为完整基准样本。录像器退出则终止本轮并保留已有片段。需要显示动作时，从事件流自动生成可开关字幕，禁止把文字画进 Agent 的观测。

例如一次实测中，动作开始于 0.500072 s，位于第 12 和 13 帧之间。第 45 帧和高清观测都采自 1.800134 s 的 tick 450，照片于 2.227710 s 就绪。回放能区分动作、曝光对应的世界状态和 Agent 可以取得照片的时间。

## 6　事件流

**时间基准。** 同一台宿主机上，每个生产者在事件发生处同时读取 UTC 墙钟和单调时钟。每条事件含 `run_id`、来源、来源内序号、事件类型、`wall_ns`、`mono_ns`、采集器收到时刻及关联 ID。纳秒值在 JSON 中用十进制字符串，界面显示 UTC 和从起点算起的秒数。保留 Codex 自报的毫秒时间，缺失时只标记本机接收时间。定期采样两个时钟的偏移，墙钟校正时记录跳变。以单调时间还原间隔，以因果 ID 和来源内序号解决同刻事件，采集器另分配递增 `seq` 方便追尾和恢复。迟到的事件保留原时间。

**关联关系。** `thread_id → turn_id → call_id → request_id → action_id → tick → obs_id`。一个 Shell 调用可以执行脚本并触发多个 RPC，单凭命令文本无法可靠重建动作。runner 给每次 Shell 绑定独立的 RPC 入口，物理端记录每次收到的实际参数。看图事件既关联本次看图的 call ID，也引用原始 obs ID。同一张图允许多次查看。

| 来源 | 需要记录的事件和内容 |
|---|---|
| runner | 环境与版本、进程启动就绪、初始提示及附图、输入、超时、信号、错误、终止原因、封存 |
| Codex | 会话与轮次开始结束、公开消息增量、工具参数和返回、重试、上下文压缩、用量和最终答复 |
| Shell | 调用 ID、命令原文、工作目录、开始结束、带时间及流名的 stdout/stderr 分块、退出码、超时与信号。额外保存实际回给模型的截断版本 |
| CLI 与物理进程 | 请求、拒绝、接收、首次施加、动作被中断、稳定和超时。每次包含实际参数及关联 tick |
| 观测 | 请求、采样 tick、渲染完成、文件发布、路径返回、看图请求、图像交付或失败。保存原图哈希和送图来源 |
| 录像与控制 | 每帧 PTS 与 tick，关节、夹爪、接触的同帧实测值，调度延迟、轨迹边界和漏帧范围。完整世界状态仅在调试时选择性保存 |

Codex 用 app-server 的 stdio 事件流接入。保留 `item/started`、`item/tool/call`、`item/completed` 以及 `turn/*` 等可见事件。动态工具接口目前为实验能力，固定已验证的 Codex 版本并在启动前做协议自检。工具实际执行由 runner 另行记录。见 [Codex App Server 协议](https://learn.chatgpt.com/docs/app-server)。

**记录的边界。** 公开事件能说明何时等待模型、何时调用工具、谁拿到了哪张图。模型内部思考、模型是否理解图片、Shell 脚本内部每个系统调用均不可从这些事件推出。拿到文件路径、请求查看、交回图片是三个不同事件。Codex 可能重采样图片。能观察到实际请求体时，额外记录实际送入的图像哈希和尺寸。否则只标注交给 Codex 的源文件，不能宣称已核实模型端的字节。工作区派生图在被查看时保留独立副本，避免后续覆盖影响回放。

**写入与恢复。** 单一记录器追加事件，原始结构化数据保留在各自流中，时间线仅引用文件及偏移。大图按哈希去重，密钥、令牌和私有认证头不落盘。在命令前后保存工作区文件增删改和内容版本，子进程组退出后收集，避免仅依赖 Codex 的文件编辑事件。记录器异常或存储耗尽时停止接收动作，保留最后完整位置和明确的中断原因。

**回放。** 通过网页的 `?run=<run_id>&t=12.5` 同步定位视频和事件流。查看记录只需要已导出的文件。

## 7　启动与验收

预期入口为 `python run.py --task oi_0243`，默认创建新目录，标准输出第一行打印本轮绝对路径。运行中的人可以从同一轮的目录查询日志。Agent 无权改变运行上限和记录策略。每轮按如下顺序检查。

1. **预检**　检查磁盘、对应版本的 Codex 工具协议、运行时、编码器和隔离。沙箱内必须能读、写、删除 work 下文件，能读 obs，无法修改 obs，也读不到宿主、任务、私有日志或另一轮的测试标记。Shell 和看图接口分别测试，含符号链接和跨轮路径。任何一项不通过即在启动 Agent 前退出。
2. **并发**　同一任务启动两轮。对其中一轮执行 q，另一轮保持原状态，互相无法读文件或发控制请求。终止任一轮，另一轮仍继续录像。
3. **计时**　运行一段异步动作并让模型端静默 10 秒。检查物理约推进 2,500 tick，视频新增约 250 帧，轨迹按时完成。对请求、采样、发布、取图和动作事件逐一做 ID 关联。所有帧必须能查到实际采样时间，所有看图调用必须能列出来源或失败原因。
4. **恢复**　测试编码积压、命令超时、非法关节、Agent 退出和记录器中断。检查动作是否重复、最终状态是否准确、已完成片段能否独立播放。正常结束、失败、被取消和记录不完整分别标记。

## 8　本机验证范围

下列记录位于 `/home/hjs/Projects/image_goal_agentic/output/261214-172716-cli-design/`。限本次机器、场景和负载。探针使用脚本安排动作，模型接口测试使用本地模拟服务，二者独立完成。

| 已做的检查 | 观测结果 |
|---|---|
| SAPIEN 3.0.2，oi_0243，250 Hz | 单次物理步进中位数约 0.024 ms。高清图热身后读取约 95 ms，PNG 编码通常约 210 ms |
| 物理、连续录像、高清图三个进程同时运行 10 秒 | 完成 2,500 tick，250 帧录像，6 份高清观测。物理调度落后 p99 约 0.225 ms |
| 逐帧核对带字幕的录像 | 960×720 H.264，250 个解码 PTS 与帧索引逐一相同。相邻采样间隔 39.824–40.178 ms。微秒是时间戳单位，画面间隔约为 40 ms |
| Codex CLI 0.177.4 app-server | 脚本发出两次动态工具请求。首次返回预设图片路径，第二次交付该图片。确认调用 ID、始末事件、图片内容传递。没有执行真实的 Panda CLI 或模型策略 |
| 隔离 | Ubuntu 上的 Bubblewrap 受 AppArmor 限制。项目改用 Landlock、seccomp 和用户 systemd。已验证两轮并发读写隔离、跨目录及链接访问拒绝、只读观测、网络限制和后台进程回收 |
| Codex CLI 与现有 MCP | 本地脚本模拟模型请求，通过实际 Codex、MCP 和 SAPIEN 验证工作区写入、越界访问拒绝、原图与派生图交付以及夹爪操作。已用真实模型运行 oi_0243，并用录制数据校验回放 |

样片和两份索引可直接检查。

```text
/home/hjs/Projects/image_goal_agentic/output/261214-172716-cli-design/demo/timeline.mp4
/home/hjs/Projects/image_goal_agentic/output/261214-172716-cli-design/demo/frames.jsonl
/home/hjs/Projects/image_goal_agentic/output/261214-172716-cli-design/demo/events.jsonl
```
