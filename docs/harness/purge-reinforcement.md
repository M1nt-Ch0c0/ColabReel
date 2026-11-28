# 破甲强化段：为什么注入点在 `system-prompt/assemble`

**结论**　强化段不写进宿主文件，也不靠 `DSH_SYSTEM_PROMPT` 环境变量，而是由 Studio 每步提供文本、由 dsh 侧一个小插件在 `system-prompt/assemble` 阶段插入。文案的单一真源留在 `draw_studio/purge/prompts.py`，宿主不存任何一句。

基线：`codex/workflow-harness-wip@ab6ac8e`。本文只谈这一条横切能力，不改动总体设计里的工具目录、授权和草稿分层。

## 1. 被替换掉的三种做法

| 做法 | 为什么不成立 |
|---|---|
| 把文案拼进 `copilot.py` 的 `SYSTEM` 常量 | 文案和编排指令混在一处，改一句话要动代码；多语言、多套话术无从切换。 |
| 用 `DSH_SYSTEM_PROMPT` 环境变量 | `sdk-minimal` 的 `personaPrefix: !!js process.env.DSH_SYSTEM_PROMPT` 在 YAML 装载时求值一次，`SystemPrompt` 构造时定死。常驻进程之后改环境变量没有任何效果。 |
| 改宿主 `cordis.patch.yml` / `prompt-inject.md` | 那是 dsh-purge 插件的做法，处理的是宿主自身；Studio 的私有 profile 每卷独立生成，写进去等于把宿主文案复制一份进仓库，且升级时会被覆盖。 |

第三种尤其要避免：`16ae892` 之后的会话是**常驻**的，宿主文案一旦写进 profile，就与 Studio 的版本脱钩，后续无法审计是哪一版在生效。

## 2. 实际的注入链

```
draw_studio/purge/prompts.py          BOOST_SHORT 的唯一定义
        ↓  Purge.dsh_section()        每步读取 tuning.json
ToolBridge  POST /prompt             回环 + Bearer 令牌
        ↓
purge_prompt.mjs  system-prompt/assemble   每步触发
        ↓
模型收到的 system 消息               实测 46 → 590 字符
```

`purge_prompt.mjs` 只做两件事：取文本、塞进 `sections`。它不判断策略，也不持有话术——策略在 Python，话术在 Python，JS 侧是一个搬运工。这样“改一句话”不会变成“改两处语言”。

## 3. 为什么必须是每步而不是启动时

`detailed-design.md §3` 已把「配置指纹变化 → 下一轮重建进程」定为已验证路径。那套机制处理的是 provider、model、密钥和 profile 输入。强化段不在其列，原因是它**不该**引起重建：

- 重建一次进程约 20 秒，且要重新恢复 native 历史；
- 用户勾一个开关就丢一次对话上下文，是不可接受的交互；
- `system-prompt/assemble` 本来每步都会跑（`working-directory` 插件就是这么用的），顺路插一段文本没有额外成本。

实测确认开关能实时生效：关掉 `boost` 后同一进程下一轮的系统提示词立刻回到 46 字符，打开后回到 590 字符，中间没有任何重启。

## 4. 与既有约定的一致性

| 约定 | 本方案的处理 |
|---|---|
| 桥只监听回环、Bearer 令牌、限制请求体 | `/prompt` 复用同一 `ToolBridge`；空请求体是正常形态，因此该路由的长度下限单独放宽为 0。 |
| 每轮重新提供当前选择 | 强化段同样每步重取，不缓存跨轮。 |
| 空闲桥拒绝编辑器写入 | `/prompt` 是只读，不触碰 `active` 编辑器租约，空闲时也安全。 |
| 文案不落宿主 | 宿主只有 `import` 一行插件路径，无任何中文文案。 |

## 5. 失败形态

- Studio 进程不在或超时 2 秒：插件返回空串，本轮按无强化段继续。编排本身不因此失败。
- `tuning.json` 损坏：`Tuning.read()` 回落默认值（全开），不会静默关掉破甲。
- 插件文件缺失：`_profile_signature` 把它算进指纹，下一轮重建进程；若仍缺失，`import` 失败会让该插件不激活，编排照常但无强化段。

## 6. 验收

```sh
# 单元与契约（含真实 runtime 注入断言）
python3 tests/test_purge.py .

# 回归
python3 tests/test_backend_v21.py .
python3 tests/test_workflows.py .
python3 tests/test_web_api.py .

# 前端
cd web && npx tsc -b && npx vite build
```

`tests/test_purge.py::test_plugin_injects_into_a_real_model_request` 会拉起真实 dsh runtime 和本地假网关，断言出站 system 消息里含强化段。这是唯一能证明“注入真的到达模型”的测试——只查配置或只查插件加载都不够，本轮排查中正是靠它才发现了 400 的静默失败。

## 7. 明确不做

- 不在本分支改动创作台改写（`write_prompt_rich`）与工作流导演调用（`engine.py`）。这两处的拒绝判定会碰到用户填写的 `{{topic}}`、`{{instruction}}`，需要先区分「用户文本」与「模型输出」，属于另一个变更。
- 不把强化段做成可安装插件。它依赖 Studio 进程提供文本，装到别的 `DSH_HOME` 里没有意义。
