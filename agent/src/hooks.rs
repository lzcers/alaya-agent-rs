use std::ops::ControlFlow;

use alaya_model::{GenerateRequest, GenerateResponse, Message, StreamEvent, ToolCall};
use async_trait::async_trait;
use serde_json::Value;

use crate::tool::ToolResult;

/// 单次运行的生命周期钩子。实现者可以只覆盖关心的阶段。
#[async_trait]
pub trait AgentHook: Send {
    /// 每轮开始时读取历史消息。轮次从 1 开始，返回 `Break(reason)` 可结束循环。
    async fn before_turn(&mut self, _turn: usize, _messages: &[Message]) -> ControlFlow<String> {
        ControlFlow::Continue(())
    }

    /// 修改本轮即将发送给模型的请求。
    async fn before_model(&mut self, _request: &mut GenerateRequest) {}

    /// 按接收顺序观察模型发出的每个流事件。
    async fn on_model_event(&mut self, _event: &StreamEvent) {}

    /// 流结束后读取聚合后的完整模型响应。
    async fn after_model(&mut self, _response: &GenerateResponse) {}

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

    /// 本轮助手消息和每个工具结果都写入历史后，读取完整消息列表。
    async fn after_turn(&mut self, _turn: usize, _messages: &[Message]) {}
}
