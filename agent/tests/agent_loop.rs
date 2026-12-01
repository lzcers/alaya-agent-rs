use std::ops::ControlFlow;

use alaya_agent::{AgentHook, AgentLoopConfig, AgentTool, LoopOutcome, ToolResult, agent_loop};
use alaya_model::{
    ContentPart, FinishReason, GenerateCapability, GenerateRequest, GenerateResponse,
    GenerateStream, Message, ModelError, PartDelta, StreamEvent, ToolCall, ToolDef,
};
use async_trait::async_trait;
use futures::stream;
use serde_json::{Value, json};

fn echo_call(id: &str) -> ContentPart {
    ContentPart::ToolCall(ToolCall {
        id: id.into(),
        name: "echo".into(),
        arguments: json!({ "value": id }),
    })
}

fn first_turn_history() -> Vec<Message> {
    vec![
        Message::user("Run both calls"),
        Message::assistant_parts(vec![echo_call("allowed"), echo_call("denied")]),
        Message::tool_result_parts(
            "allowed",
            vec![ContentPart::text("edited"), ContentPart::text("reviewed")],
            false,
        ),
        Message::tool_result_parts("denied", vec![ContentPart::text("permission denied")], true),
    ]
}

struct ScriptedModel;

#[async_trait]
impl GenerateCapability for ScriptedModel {
    async fn generate(&self, _: GenerateRequest) -> Result<GenerateResponse, ModelError> {
        unreachable!("this loop uses streaming")
    }

    async fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> Result<GenerateStream, ModelError> {
        assert_eq!(request.model, "model");
        assert_eq!(request.tools.unwrap()[0].name, "echo");
        let (prompt, history) = request.messages.split_first().unwrap();
        assert_eq!(prompt, &Message::system("request scope"));
        let events = if history == [Message::user("Run both calls")] {
            vec![
                StreamEvent::Part(echo_call("allowed")),
                StreamEvent::Part(echo_call("denied")),
                StreamEvent::Finished {
                    reason: Some(FinishReason::ToolCalls),
                },
            ]
        } else {
            assert_eq!(history, first_turn_history());
            vec![
                StreamEvent::Delta(PartDelta::Text { text: "do".into() }),
                StreamEvent::Delta(PartDelta::Text { text: "ne".into() }),
                StreamEvent::Finished {
                    reason: Some(FinishReason::Stop),
                },
            ]
        };
        Ok(Box::pin(stream::iter(events.into_iter().map(Ok))))
    }
}

struct EchoTool(ToolDef);

#[async_trait]
impl AgentTool for EchoTool {
    fn definition(&self) -> &ToolDef {
        &self.0
    }

    async fn execute(&self, arguments: Value) -> ToolResult {
        assert_eq!(arguments, json!({ "value": "edited" }));
        Ok(vec![ContentPart::text(
            arguments["value"].as_str().unwrap(),
        )])
    }
}

#[derive(Default)]
struct RecordingHook {
    trace: Vec<&'static str>,
}

#[async_trait]
impl AgentHook for RecordingHook {
    async fn before_turn(&mut self, _: usize, _: &[Message]) -> ControlFlow<String> {
        self.trace.push("before turn");
        ControlFlow::Continue(())
    }

    async fn before_model(&mut self, request: &mut GenerateRequest) {
        self.trace.push("before model");
        request.messages.insert(0, Message::system("request scope"));
    }

    async fn on_model_event(&mut self, event: &StreamEvent) {
        self.trace.push(match event {
            StreamEvent::Part(ContentPart::ToolCall(call)) if call.id == "allowed" => {
                "allowed call"
            }
            StreamEvent::Part(ContentPart::ToolCall(call)) if call.id == "denied" => "denied call",
            StreamEvent::Delta(PartDelta::Text { text }) if text == "do" => "first delta",
            StreamEvent::Delta(PartDelta::Text { text }) if text == "ne" => "second delta",
            StreamEvent::Finished { .. } => "finished",
            other => panic!("unexpected event {other:?}"),
        });
    }

    async fn after_model(&mut self, _: &GenerateResponse) {
        self.trace.push("after model");
    }

    async fn before_tool(&mut self, call: &ToolCall, arguments: &mut Value) -> Result<(), String> {
        if call.id == "allowed" {
            self.trace.push("allow");
            arguments["value"] = json!("edited");
            Ok(())
        } else {
            self.trace.push("deny");
            Err("permission denied".into())
        }
    }

    async fn after_tool(&mut self, _: &ToolCall, result: &mut ToolResult) {
        match result {
            Ok(parts) => {
                self.trace.push("tool succeeded");
                parts.push(ContentPart::text("reviewed"));
            }
            Err(_) => self.trace.push("tool rejected"),
        }
    }

    async fn after_turn(&mut self, _: usize, _: &[Message]) {
        self.trace.push("after turn");
    }
}

#[tokio::test]
async fn hooks_control_requests_and_tool_results_across_turns() {
    let tool = EchoTool(ToolDef {
        name: "echo".into(),
        description: "Echo the value".into(),
        parameters: json!({ "type": "object", "properties": { "value": { "type": "string" } } }),
    });
    let mut hook = RecordingHook::default();
    let mut messages = vec![Message::user("Run both calls")];
    let outcome = agent_loop(
        &ScriptedModel,
        &AgentLoopConfig::new("model"),
        &mut messages,
        &[&tool],
        &mut [&mut hook],
    )
    .await
    .unwrap();

    let LoopOutcome::Completed(response) = outcome else {
        panic!("expected a completed run");
    };
    assert_eq!(response.message, Message::assistant("done"));
    assert_eq!(response.finish_reason, Some(FinishReason::Stop));
    let mut expected = first_turn_history();
    expected.push(response.message);
    assert_eq!(messages, expected);
    assert_eq!(
        hook.trace,
        [
            "before turn",
            "before model",
            "allowed call",
            "denied call",
            "finished",
            "after model",
            "allow",
            "tool succeeded",
            "deny",
            "tool rejected",
            "after turn",
            "before turn",
            "before model",
            "first delta",
            "second delta",
            "finished",
            "after model",
            "after turn",
        ]
    );
}
