use alaya_model::{ContentPart, ToolDef};
use async_trait::async_trait;
use serde_json::Value;

/// 工具返回的多模态内容块或供模型读取的错误说明。
pub type ToolResult = Result<Vec<ContentPart>, String>;

/// 模型可调用的工具。定义中的名称用于匹配模型发出的调用。
#[async_trait]
pub trait AgentTool: Send + Sync {
    fn definition(&self) -> &ToolDef;

    /// 使用经过 `before_tool` 钩子处理的参数执行调用。
    async fn execute(&self, arguments: Value) -> ToolResult;
}
