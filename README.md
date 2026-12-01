# alaya-agent-rs

> "What I cannot create, I do not understand."  
> —— Richard Feynman

一个用 Rust 编写的 LLM Agent 框架。`alaya-model` 提供统一多模态模型接口，`alaya-agent` 提供可直接调用的无状态 `agent_loop`。调用方持有消息历史，可以在每次运行时传入工具和生命周期钩子。

## 特性

- **四层模型调用栈** —— 传输层（HTTP 字节流 + 完整 SSE 事件）/ 厂商层（地址、认证与签名钩子）/ 协议层（wire ↔ 域 IR 映射）/ 能力层（统一多模态 `GenerateCapability`）/ 分发层（能力画像校验 + 别名映射 + 主备切换）
- **统一多模态内容 IR** —— 所有角色（System / User / Assistant / Tool）共享统一的 `ContentPart` 与 `MediaSource`（Text / Image / Audio / Video / File / Reasoning+Signature / ToolCall / 多模态 ToolResult），支持任意模态输入与输出
- **事件化流式接口** —— `BoxStream<'static, Result<StreamEvent, ModelError>>` 显式传播流内错误，统一承载文本、推理、推理签名、音频流、图片与工具调用，并正确捕获尾部 `Usage`
- **多厂商接入友好** —— 内置 `Auth::Bearer` / `Header` / `QueryParam` / `Custom(RequestAuth)` 动态签名钩子；OpenAI 兼容厂商一行接入，自有协议厂商仅需实现 1 个 `GenerateCapability`
- **无状态 Agent Loop** —— `agent_step` 运行一轮模型调用，按顺序执行该轮工具并将消息写回调用方的历史。`agent_loop` 根据每轮结果决定是否再次调用 `agent_step`。
- **生命周期钩子** —— `AgentHook` 支持调整模型请求、观察流事件、检查工具参数和修改工具结果。

## Workspace 结构

本项目是一个多 crate Cargo Workspace，底层模型调用栈与上层 Agent 编排完全解耦，可独立按需引入：

```text
├── model/   # alaya-model：transport / providers / protocols / capability / router / endpoints / message / usage
└── agent/   # alaya-agent（依赖 alaya-model）：agent_loop / agent_step / AgentTool / AgentHook
```

## 架构

```text
调用方持有 Vec<Message>、工具和钩子
  └─ agent_loop              管理轮次与上限
      └─ agent_step          执行一轮，调用方也可直接使用
          ├─ AgentHook           在本轮对应阶段调用
          ├─ AgentTool           按名称执行工具
          └─ GenerateCapability  调用端点或 ModelRouter
              └─ 协议适配器 → Provider → Transport
```

各层职责与依赖方向：

| 层 | 模块 | 形态 | 知道什么 | 不知道什么 |
|----|------|------|----------|------------|
| 分发层 | `router` | `ModelRouter` | 逻辑模型名 → 上游模型名 / `ModelProfile` / 适配器与主备 | 协议细节 |
| 能力层 | `capability` | **trait** | 统一域接口 `GenerateCapability`、`GenerateRequest`、`GenerateConfig`、`OutputSpec`、`GenerateResponse`、`StreamEvent`、`ModelProfile`、`ModelError` | HTTP、JSON 形状 |
| 协议层 | `protocols` | 适配器 | 端点路径、wire 结构体、厂商字段与模态编码 | 模型路由、`base_url` |
| 厂商 | `providers` | **值** | `base_url`、默认请求头、`Auth`（Bearer / Header / Query / 动态签名） | 端点路径、wire 形状、路由 |
| 传输层 | `transport` | **trait** | 连接、超时、代理、完整 SSE 分帧（`event/data/id`）、原始字节流 | 厂商、密钥、业务操作 |
| 目录 | `endpoints` | 组合根 | 厂商地址、认证、把端点接到正确的协议上 | — |

依赖链：`router → capability ← protocols → providers → transport`。

## 快速开始

### 运行 Agent 并记录模型用量

设置 `DEEPSEEK_API_KEY`。示例使用 `tokio` 运行异步入口，使用 `async-trait` 实现钩子。

```rust
use alaya_agent::{AgentHook, AgentLoopConfig, LoopOutcome, agent_loop};
use alaya_model::{Message, ModelError, StreamEvent, endpoints::deepseek_from_env};
use async_trait::async_trait;

struct UsageLog;

#[async_trait]
impl AgentHook for UsageLog {
    async fn on_model_event(&mut self, event: &StreamEvent) {
        if let StreamEvent::Usage(usage) = event {
            eprintln!("本次模型调用使用了 {} 个 token", usage.total_tokens);
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let model = deepseek_from_env()?;
    let config = AgentLoopConfig::new("deepseek-chat");
    let mut messages = vec![Message::user("用一句话解释 SSE。")];
    let mut log = UsageLog;

    match agent_loop(model.as_ref(), &config, &mut messages, &[], &mut [&mut log]).await? {
        LoopOutcome::Completed(response) => println!("{}", response.message.text()),
        LoopOutcome::MaxTurns => eprintln!("已达到轮次上限"),
    }
    Ok(())
}
```

要继续对话，向同一个 `messages` 追加用户消息后再次调用。`agent_loop` 用 `config.max_turns` 限制本次运行的轮数，默认值为 10。`config.generate` 使用模型层的 `GenerateConfig`。

### 由宿主调度下一轮

宿主可以在每轮结束后读取模型响应、保存消息历史并决定何时继续。例如在上例的 `main` 中，将 `agent_loop` 的 `match` 替换为一次单轮调用。

```rust
use alaya_agent::{StepOutcome, agent_step};

match agent_step(model.as_ref(), &config, &mut messages, &[], &mut [&mut log]).await? {
    StepOutcome::Continue(response) => {
        // 工具结果已写入 messages。下次调用 agent_step 时直接传回这份历史。
        eprintln!("本轮请求了 {} 次工具调用", response.message.tool_calls().len());
    }
    StepOutcome::Completed(response) => println!("{}", response.message.text()),
}
```

### 工具和钩子

工具实现 `AgentTool`，用 `definition()` 声明名称、描述及参数的 JSON Schema，在 `execute(arguments)` 中返回内容块或错误说明。将工具引用作为第四个参数传入 `agent_loop`。同一条助手消息中的工具调用按顺序执行，每份结果都关联原始调用 ID。

每个 `AgentHook` 只需实现关心的方法。多个钩子按传入顺序调用。

| 钩子 | 时机与作用 |
|------|------------|
| `before_model` | 修改本轮发给模型的 `GenerateRequest` |
| `on_model_event` | 按接收顺序观察 `StreamEvent` |
| `before_tool` | 检查原始调用，修改传给工具的参数，或返回 `Err(reason)` 拒绝该调用 |
| `after_tool` | 修改即将写入历史的 `ToolResult` |

### 最简示例：文本对话（仅依赖 `alaya-model`）

```rust
use alaya_model::{
    GenerateCapability, GenerateRequest, Message, ModelProfile, ModelRouter,
    endpoints::deepseek_from_env,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = deepseek_from_env()?;
    let mut router = ModelRouter::new();
    router.register("deepseek-chat", ModelProfile::text(), model);

    let response = router
        .generate(GenerateRequest::new(
            "deepseek-chat",
            vec![Message::user("你好，介绍一下你自己。")],
        ))
        .await?;

    println!("{}", response.message.text());
    Ok(())
}
```

### 流式对话

```rust
use alaya_model::{
    GenerateCapability, GenerateRequest, Message, ModelProfile, ModelRouter, PartDelta, StreamEvent,
    endpoints::openrouter_from_env,
};
use futures::StreamExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = openrouter_from_env()?;
    let mut router = ModelRouter::new();
    router.register("google/gemini-2.5-flash", ModelProfile::omni(), model);

    let mut stream = router
        .generate_stream(GenerateRequest::new(
            "google/gemini-2.5-flash",
            vec![Message::user("从 1 数到 5")],
        ))
        .await?;

    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::Delta(PartDelta::Text { text }) => print!("{text}"),
            StreamEvent::Delta(PartDelta::Reasoning { text }) => eprint!("[推理] {text}"),
            _ => {}
        }
    }

    Ok(())
}
```

### 图片 / 音频生成（统一入口）

```rust
use alaya_model::{
    AudioOptions, GenerateCapability, GenerateRequest, ImageOptions, ModelProfile, ModelRouter,
    endpoints::openrouter_from_env,
};

let model = openrouter_from_env()?;
let mut router = ModelRouter::new();
router.register(
    "black-forest-labs/flux.2-klein-4b",
    ModelProfile::image_generation(),
    model.clone(),
);
router.register(
    "google/lyria-3-clip-preview",
    ModelProfile::audio_generation(),
    model,
);

// 生图：统一返回 ContentPart::Image(MediaSource)
let image_resp = router
    .generate(GenerateRequest::image_with(
        "black-forest-labs/flux.2-klein-4b",
        "日落下的山峦",
        ImageOptions::new().with_aspect_ratio("16:9").with_resolution("1K"),
    ))
    .await?;

// 生音：统一返回 ContentPart::Audio(MediaSource + transcript)
let audio_resp = router
    .generate(GenerateRequest::audio_with(
        "google/lyria-3-clip-preview",
        "一段轻快的钢琴循环",
        AudioOptions::new().with_format("wav"),
    ))
    .await?;
```

### 接入新厂商

| 厂商情况 | 需要实现 | 代码 |
|----------|----------|------|
| **兼容 OpenAI** | **0 个 trait** | `endpoints::openai_compatible(name, key, base_url)` |
| **自有协议**（Anthropic / Gemini / Bedrock） | **1 个 `GenerateCapability` trait**；认证由 `Provider::with_header_auth` / `with_query_auth` / `with_auth(Auth::Custom(...))` 承担 | 见 `model/tests/unit/custom_vendor.rs` |

## 模块说明

| Crate | 模块 | 说明 |
|-------|------|------|
| `alaya-model` | `message` / `usage` | 统一多模态域 IR：`Message`、`MessageRole`、`Modality`、`ContentPart`、`MediaSource`、`ToolDef`、`ToolCall`、`Usage` |
| `alaya-model` | `capability` | 统一能力层：`GenerateCapability`、`GenerateRequest`、`GenerateConfig`、`OutputSpec`、`GenerateResponse`、`StreamEvent`、`StreamAccumulator`、`ModelProfile`、`ModelError` |
| `alaya-model` | `protocols` | 协议层：`OpenAiCompatible`、`OpenRouterImages` |
| `alaya-model` | `endpoints` | 端点预设：`openai_compatible`、`deepseek`、`openrouter` |
| `alaya-model` | `providers` | 厂商身份：`Provider`、`Auth`、`RequestAuth` |
| `alaya-model` | `transport` | 传输层：`Transport` trait、`HttpTransport`、`HttpRequest` / `HttpResponse`、`SseEvent`、`TransportError` |
| `alaya-model` | `router` | 分发层：`ModelRouter`、`ModelRoute`（能力画像校验、逻辑名/别名映射、主备切换） |
| `alaya-agent` | `agent_loop`、`agent_step`、`AgentTool`、`AgentHook` | 单轮执行、多轮调度、工具与生命周期回调 |

## 环境变量

| 变量 | 说明 | 必需 |
|------|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥 | 使用 DeepSeek 时 |
| `DEEPSEEK_BASE_URL` | DeepSeek API 地址（默认 `https://api.deepseek.com`） | 否 |
| `OPENROUTER_API_KEY` | OpenRouter API 密钥 | 使用 OpenRouter 时 |
| `OPENROUTER_BASE_URL` | OpenRouter API 地址（默认 `https://openrouter.ai/api/v1`） | 否 |
| `OPENROUTER_HTTP_REFERER` | OpenRouter HTTP-Referer 头 | 否 |
| `OPENROUTER_X_TITLE` | OpenRouter X-Title 头 | 否 |

## License

MIT
