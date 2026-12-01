use std::collections::HashSet;
use std::ops::ControlFlow;

use alaya_model::{
    ContentPart, FinishReason, GenerateCapability, GenerateConfig, GenerateRequest,
    GenerateResponse, Message, ModelError, StreamAccumulator, ToolCall, ToolChoice,
};
use futures::StreamExt;

use crate::{AgentHook, AgentTool, ToolResult};

/// 每次运行使用的模型、生成参数和模型调用次数上限。
#[derive(Debug, Clone)]
pub struct AgentLoopConfig {
    pub model: String,
    pub generate: GenerateConfig,
    pub max_turns: usize,
}

impl AgentLoopConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            generate: GenerateConfig::default(),
            max_turns: 10,
        }
    }
}

#[derive(Debug)]
pub enum LoopOutcome {
    /// 最后一条模型响应及其结束原因和用量。
    Completed(GenerateResponse),
    /// 已提交最后一轮工具结果。可以传回同一份历史继续运行。
    MaxTurns,
    /// 某个 before_turn 钩子在发出模型请求前结束了运行。
    Stopped(String),
}

/// 借用调用方的消息历史，驱动模型和工具，直到完成、达到轮次上限或钩子要求停止。
///
/// 每轮按注册顺序调用钩子，按模型给出的顺序执行工具。助手消息和对应的全部工具结果
/// 一起追加到历史中。模型请求或流读取失败时，之前已提交的轮次仍然可用。
pub async fn agent_loop(
    model: &dyn GenerateCapability,
    config: &AgentLoopConfig,
    messages: &mut Vec<Message>,
    tools: &[&dyn AgentTool],
    hooks: &mut [&mut dyn AgentHook],
) -> Result<LoopOutcome, ModelError> {
    let mut names = HashSet::new();
    let mut definitions = Vec::with_capacity(tools.len());
    for tool in tools {
        let definition = tool.definition();
        if !names.insert(&definition.name) {
            return Err(ModelError::InvalidRequest(format!(
                "duplicate tool name: {}",
                definition.name
            )));
        }
        definitions.push(definition.clone());
    }
    let definitions = (!definitions.is_empty()).then_some(definitions);

    for turn in 1..=config.max_turns {
        for hook in &mut *hooks {
            if let ControlFlow::Break(reason) = hook.before_turn(turn, messages).await {
                return Ok(LoopOutcome::Stopped(reason));
            }
        }

        let mut request = GenerateRequest::new(&config.model, messages.clone())
            .with_config(config.generate.clone())
            .with_tools(definitions.clone());
        for hook in &mut *hooks {
            hook.before_model(&mut request).await;
        }
        let available_tools = offered_tools(tools, &request);
        let response = generate(model, request, hooks).await?;
        let calls = validate_tool_calls(&response)?;
        let mut results = Vec::with_capacity(calls.len());
        for call in calls {
            let mut result = execute_tool(call, &available_tools, hooks).await;
            for hook in &mut *hooks {
                hook.after_tool(call, &mut result).await;
            }
            let message = match result {
                Ok(parts) => Message::tool_result_parts(&call.id, parts, false),
                Err(reason) => {
                    Message::tool_result_parts(&call.id, vec![ContentPart::text(reason)], true)
                }
            };
            results.push(message);
        }
        let completed = results.is_empty();
        messages.push(response.message.clone());
        messages.extend(results);
        for hook in &mut *hooks {
            hook.after_turn(turn, messages).await;
        }
        if completed {
            return Ok(LoopOutcome::Completed(response));
        }
    }
    Ok(LoopOutcome::MaxTurns)
}

async fn execute_tool(
    call: &ToolCall,
    tools: &[&dyn AgentTool],
    hooks: &mut [&mut dyn AgentHook],
) -> ToolResult {
    let mut arguments = call.arguments.clone();
    for hook in hooks {
        hook.before_tool(call, &mut arguments).await?;
    }
    let tool = tools
        .iter()
        .find(|tool| tool.definition().name == call.name)
        .ok_or_else(|| format!("tool unavailable for this turn: {}", call.name))?;
    tool.execute(arguments).await
}

// 前置钩子可以收窄本轮提供给模型的工具。执行时使用相同范围。
fn offered_tools<'a>(
    tools: &[&'a dyn AgentTool],
    request: &GenerateRequest,
) -> Vec<&'a dyn AgentTool> {
    tools
        .iter()
        .copied()
        .filter(|tool| {
            let name = &tool.definition().name;
            let offered = request.tools.iter().flatten().any(|def| def.name == *name);
            offered
                && match &request.config.tool_choice {
                    Some(ToolChoice::None) => false,
                    Some(ToolChoice::Tool { name: selected }) => selected == name,
                    _ => true,
                }
        })
        .collect()
}

async fn generate(
    model: &dyn GenerateCapability,
    request: GenerateRequest,
    hooks: &mut [&mut dyn AgentHook],
) -> Result<GenerateResponse, ModelError> {
    let mut stream = model.generate_stream(request).await?;
    let mut acc = StreamAccumulator::new();
    while let Some(event) = stream.next().await {
        let event = event?;
        acc.push(&event);
        for hook in &mut *hooks {
            hook.on_model_event(&event).await;
        }
    }
    let response = acc.finish();
    for hook in &mut *hooks {
        hook.after_model(&response).await;
    }
    Ok(response)
}

// 在执行第一个工具前验证整批调用，确保每个工具结果都能关联到历史中的调用。
fn validate_tool_calls(response: &GenerateResponse) -> Result<Vec<&ToolCall>, ModelError> {
    let calls = response.message.tool_calls();
    if response.message.content.is_empty() && response.finish_reason.is_none() {
        return Err(ModelError::NoResponse);
    }
    if matches!(response.finish_reason, Some(FinishReason::ToolCalls)) && calls.is_empty() {
        return Err(ModelError::Decode(
            "model requested tools without any calls".into(),
        ));
    }
    if !calls.is_empty()
        && matches!(
            response.finish_reason,
            Some(FinishReason::Length | FinishReason::ContentFilter)
        )
    {
        return Err(ModelError::Decode(
            "model returned interrupted tool calls".into(),
        ));
    }
    let mut ids = HashSet::new();
    if calls
        .iter()
        .any(|call| call.id.is_empty() || !ids.insert(&call.id))
    {
        return Err(ModelError::Decode(
            "tool call IDs must be nonempty and unique within a turn".into(),
        ));
    }

    Ok(calls)
}
