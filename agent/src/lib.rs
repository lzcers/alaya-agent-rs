//! 无状态的 Agent 循环。调用方持有消息历史、工具和钩子。

mod agent_loop;
mod agent_step;
mod hooks;
mod tool;

pub use agent_loop::{AgentLoopConfig, LoopOutcome, agent_loop};
pub use agent_step::{StepOutcome, agent_step};
pub use hooks::AgentHook;
pub use tool::{AgentTool, ToolResult};
