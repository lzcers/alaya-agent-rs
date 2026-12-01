use alaya_model::{GenerateCapability, GenerateConfig, GenerateResponse, Message, ModelError};

use crate::{AgentHook, AgentTool, StepOutcome, agent_step};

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
}

/// 借用调用方的消息历史，驱动模型和工具，直到完成或达到轮次上限。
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
    for _ in 0..config.max_turns {
        match agent_step(model, config, messages, tools, hooks).await? {
            StepOutcome::Continue(_) => continue,
            StepOutcome::Completed(response) => return Ok(LoopOutcome::Completed(response)),
        }
    }
    Ok(LoopOutcome::MaxTurns)
}
