use std::collections::HashSet;

use alaya_model::{
    ContentPart, FinishReason, GenerateCapability, GenerateRequest, GenerateResponse, Message,
    ModelError, StreamAccumulator, ToolCall, ToolChoice,
};
use futures::StreamExt;

use crate::{AgentHook, AgentLoopConfig, AgentTool, ToolResult};

/// 一轮执行提交后的状态，两种结果都携带本轮完整模型响应。
#[derive(Debug)]
pub enum StepOutcome {
    /// 工具结果已写入历史，可继续调用模型。
    Continue(GenerateResponse),
    /// 本轮已生成最终回复。
    Completed(GenerateResponse),
}

/// 执行一次模型调用和它产生的全部工具调用，然后将这一轮的消息写入历史。
/// 直接调用时由宿主决定下一轮的时机和轮数上限。
pub async fn agent_step(
    model: &dyn GenerateCapability,
    config: &AgentLoopConfig,
    messages: &mut Vec<Message>,
    tools: &[&dyn AgentTool],
    hooks: &mut [&mut dyn AgentHook],
) -> Result<StepOutcome, ModelError> {
    // 组装 tool definitions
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

    // 发起模型调用请求
    let mut request = GenerateRequest::new(&config.model, messages.clone())
        .with_config(config.generate.clone())
        .with_tools(definitions);
    for hook in &mut *hooks {
        hook.before_model(&mut request).await;
    }
    let available_tools = offered_tools(tools, &request);
    let response = generate(model, request, hooks).await?;

    // 发起工具调用请求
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
    if completed {
        Ok(StepOutcome::Completed(response))
    } else {
        Ok(StepOutcome::Continue(response))
    }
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
    Ok(acc.finish())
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
