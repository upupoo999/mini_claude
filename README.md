# Mini Claude

一个从零实现的轻量级编码 Agent CLI（纯 Python，无 LangChain 依赖）。
以 Claude Agent SDK / Codex 的设计理念组织：**事件驱动的运行循环 + 协议化扩展点 + 分层沙盒**。

## ✨ 特性

- **Agentic 循环**：模型自主决策 → 并行工具执行 → 结果回填 → 迭代直到完成
- **L2 真流式**：逐 delta 输出（Live 渲染，结束时替换为 Markdown 富文本）
- **受控并行**：只读工具 `gather` 并发、按请求顺序回填
- **权限系统**：规则引擎（allow/ask/deny）+ 5 种模式 + 危险命令/敏感路径/工作区边界检查
- **分级上下文压缩**：Layer 0 裁剪 → Layer 1 窗口化+摘要 → Layer 2 强制；压缩前全量归档，`/restore` 可回滚
- **分层沙盒**：L1 软沙盒（超时/进程组 kill/env 白名单/输出上限）+ L2 bwrap 硬隔离（只读根+工作区可写+断网）
- **会话管理**：多会话持久化，`/resume` 按时间倒排选择；每次启动独立会话
- **扩展点**：内置工具 / MCP Server / Skill / Hooks 全部协议化
- **可观测性**：事件 JSONL 落盘（`--record`）+ `--trace` 轨迹渲染 + `/stats` token 记账

## 🏗️ 架构

```
entrypoints/          CLI / REPL / Plan 状态机
bootstrap/            Composition Root：组装 model/tools/policy/approval/loop
transport/            Presenter（渲染）+ ApprovalHandler（审批）
runtime/              AgentLoop 主循环 / Hooks / 预算守卫
models/               OpenAI 兼容模型适配器（complete + stream）
tools/                Tool 协议实现：内置工具 / MCP / 权限 / 检查点
execution/            执行层：LocalExecEnv（软）/ BwrapExecEnv（硬）
context/              上下文组装：CLAUDE.md / memory / skill 注入 + 分级压缩
session/              会话持久化（按项目隔离，原子写）
observability/        Recorder / Tracing / Stats 记账
core/                 纯领域类型：Event / Message / Run / Protocol
config/               AgentConfig（静态能力）/ RunConfig（动态约束）
```

依赖方向（单向，核心不依赖上层实现）：

```
entrypoints → bootstrap → runtime/transport
                ↓
models / tools / context / session / observability
                ↓
              core（协议与类型）
```

**三个核心概念**（贯穿全项目）：
- **State**：系统当前处于什么状态（RunState / 压缩水位）
- **Event**：刚才发生了什么（不可变事实，流向 Recorder）
- **Hook**：在运行路径的固定位置允许干预行为（控制点，与 Event 分离）

## 🚀 快速开始

```bash
# 安装（editable，含全部依赖）
cd mini-claude
pip install -e .

# 配置模型（TOML）——~/.mini_claude/config.toml
mini-claude config --edit            # 没有文件就按模板创建（0600）并用 $EDITOR 打开
# 或手工创建，内容形如：
#   model = "deepseek-chat"
#   model_provider = "deepseek"
#   [model_providers.deepseek]
#   base_url = "https://api.deepseek.com/v1"
#   api_key = "sk-xxx"               # 必填（敏感）
#   temperature = 0.2                # provider 段其余键原样透传给请求
#   [agent]                          # 权限模式 / 轮数 / 超时 / 工具清单 / 系统提示
#   [context]                        # 上下文窗口 / 阈值 / 保留轮数

# 运行
mini-claude                          # 进入 REPL
mini-claude "修复 xxx 的 bug"        # 一次性任务
```

> 配置**只来自 `~/.mini_claude/config.toml`**（结构对齐 Codex），不读环境变量；
> `-m/--model`、`--api-base` 已移除。改完重启生效。
> `mini-claude config` 打印路径（文件缺失时连模板一起打印）；`--edit` 用 `$EDITOR` 打开。

## 🖥️ CLI 参数

| 参数 | 说明 |
|---|---|
| `-y / --yolo` | 绕过权限确认（deny 规则仍生效） |
| `--plan` | Plan 模式：只读探索 + 写计划文件 |
| `--accept-edits` | 自动接受文件编辑 |
| `--dont-ask` | 自动拒绝确认（CI） |
| `--resume [ID]` | 恢复会话（无 ID = 最近一个） |
| `--max-turns N` | 一次性任务的最大轮次（缺省用 `[agent].max_turns`，默认 50；REPL 只看配置） |
| `--timeout SECONDS` | 单次运行墙钟上限（0 = 不限；缺省用 `[agent].timeout_s`） |
| `config [--edit]` | 打印配置路径；`--edit` 创建模板并用 `$EDITOR` 打开 |
| `--record` | 记录轨迹 JSONL（benchmark/eval 用） |
| `--trace [RUN_ID]` | 渲染轨迹（无 ID 列出最近 10 条） |
| `--sandbox bwrap` | run_shell 走 bwrap 硬沙盒（缺失自动回退） |

## 💬 REPL 命令

| 分类 | 命令 |
|---|---|
| 会话 | `/resume`（列表选择）· `exit` |
| 上下文 | `/compact` · `/history` · `/restore <seq>` |
| 工具 | `/undo [N]`（文件回滚） |
| 权限 | `/mode [default\|acceptEdits\|bypassPermissions\|dontAsk]` |
| 统计 | `/stats` · `/status` |
| MCP | `/mcp [server]` |
| 技能 | `/skill [name]` |
| Plan | `/plan <任务>` · `/execute` · `/revise <反馈>` · `/cancel` · `/plan-path` |
| 其他 | `/help` · `/verbose` · `/` Tab 补全 · **ESC/Ctrl+C 中断当前响应** |

## 🔐 权限模式

| 模式 | 行为 |
|---|---|
| default | 只读自动放行；写文件/命令需确认（fail-closed） |
| acceptEdits | 写/编辑自动放行；run_shell 仍确认 |
| bypassPermissions | 全部放行（deny 规则仍生效） |
| dontAsk | 未预批准的直接拒绝（CI） |
| plan | 只读探索 + 只写 plan 文件（含只读 shell） |

拒绝时可补充说明（`n` 后输入），备注会发给模型让它调整。

## 🧪 沙盒

- **L1 软沙盒（默认）**：超时、进程组 kill、环境变量白名单（不透传密钥）、输出上限
- **L2 硬沙盒（`--sandbox bwrap`）**：只读根 + 工作区可写 + 断网；跑不可信代码或 `--yolo` 时建议开启

## 📊 可观测性

```bash
mini-claude --record                 # 记录轨迹（runs/<日期>/<id>.jsonl + index）
mini-claude --trace                  # 列出最近轨迹
mini-claude --trace <run_id>         # 渲染某次轨迹
# REPL 内 /stats 查看 token 消耗
```

## 📁 文档

入口见 `docs/README.md`（按问题找文档）。现状：`architecture.md`（全局架构）· `modules.md`（模块拆解）· `tech-debt.md`（已知问题）；专项在 `docs/topics/`（`sandbox` / `mcp` / `eval` / `manual-test`）；面试素材在 `docs/interview/`；规划在 `docs/planning/`；历史归档在 `docs/legacy/`。

> `docs/`、`specs/`、`CONTRIBUTING.md` 为本地开发文档，未纳入版本库（见 `.gitignore`）。

## ✅ 测试

```bash
python -m unittest discover -s tests   # 247 个测试（unittest discover 实测）
```
