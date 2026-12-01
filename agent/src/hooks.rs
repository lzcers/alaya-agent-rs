use alaya_model::{GenerateRequest, StreamEvent, ToolCall};
use async_trait::async_trait;
use serde_json::Value;

use crate::tool::ToolResult;

/// 单次运行的生命周期钩子。实现者可以只覆盖关心的阶段。
#[async_trait]
pub trait AgentHook: Send {
    /// 修改本轮即将发送给模型的请求。
    async fn before_model(&mut self, _request: &mut GenerateRequest) {}

    /// 按接收顺序观察模型发出的每个流事件。
    async fn on_model_event(&mut self, _event: &StreamEvent) {}

    /// 读取模型的原始调用，调整实际执行参数。返回错误可拒绝本次工具调用。
    async fn before_tool(
        &mut self,
        _call: &ToolCall,
        _arguments: &mut Value,
    ) -> Result<(), String> {
        Ok(())
    }

    /// 根据模型的原始调用检查或修改即将写入历史的工具结果。
    async fn after_tool(&mut self, _call: &ToolCall, _result: &mut ToolResult) {}
}
