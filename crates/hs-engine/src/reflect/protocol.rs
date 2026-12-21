//! Reflect-specific schema turns. Rig performs every provider call and schema
//! translation; reflect owns its function declarations and conversation (D-045).
use std::{borrow::Cow, collections::HashMap, fmt, sync::Arc};

use hs_core::{Error, Result, types::JsonObject};
use hs_models::llm::CompletionResponse;
use rig_core::completion::message::{AssistantContent, ToolCall};
use schemars::Schema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ToolName {
    SearchMentalModels,
    ReadMentalModels,
    SearchObservations,
    Recall,
    Expand,
    Done,
}

impl ToolName {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SearchMentalModels => "search_mental_models",
            Self::ReadMentalModels => "read_mental_models",
            Self::SearchObservations => "search_observations",
            Self::Recall => "recall",
            Self::Expand => "expand",
            Self::Done => "done",
        }
    }
}

impl fmt::Display for ToolName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ToolDefinition {
    pub name: ToolName,
    pub description: String,
    pub parameters: Value,
    #[serde(skip)]
    prepared: Option<Arc<PreparedTool>>,
}

impl ToolDefinition {
    pub fn prepare(&mut self) -> Result<()> {
        self.prepared = Some(Arc::new(PreparedTool::new(
            self.name,
            &self.description,
            closed(self.parameters.clone()),
        )?));
        Ok(())
    }

    pub fn invalidate(&mut self) {
        self.prepared = None;
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Call {
    pub name: ToolName,
    pub arguments: JsonObject,
}

fn closed(mut schema: Value) -> Value {
    if let Some(object) = schema.as_object_mut() {
        if object.get("type").and_then(Value::as_str) == Some("object") {
            let required = object
                .get("required")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if let Some(properties) = object.get_mut("properties").and_then(Value::as_object_mut) {
                // The reasoning note comes last, so constrained generation
                // writes the argument before the explanation.
                if let Some(reason) = properties.shift_remove("reason") {
                    properties.insert("reason".into(), reason);
                }
                for (name, property) in properties.iter_mut() {
                    if !required.iter().any(|value| value.as_str() == Some(name)) {
                        *property = json!({"anyOf": [property.take(), {"type":"null"}]});
                    }
                }
                let names = json!(properties.keys().collect::<Vec<_>>());
                object.insert("required".into(), names);
                object.insert("additionalProperties".into(), json!(false));
            }
        }
        for value in object.values_mut() {
            *value = closed(value.take());
        }
    } else if let Some(array) = schema.as_array_mut() {
        for value in array {
            *value = closed(value.take());
        }
    }
    schema
}

#[derive(Debug)]
struct Turn {
    schema: Schema,
    instruction: String,
}

#[derive(Debug)]
struct PreparedTool {
    option: Value,
    named: Option<Arc<Turn>>,
}

impl PreparedTool {
    fn new(name: ToolName, description: &str, mut schema: Value) -> Result<Self> {
        let option = json!({
            "type":"object", "properties":{"name":{"type":"string","enum":[name]},"arguments":schema},
            "required":["name","arguments"],"additionalProperties":false
        });
        let named = if matches!(
            name,
            ToolName::SearchMentalModels
                | ToolName::SearchObservations
                | ToolName::Recall
                | ToolName::Done
        ) {
            schema["title"] = json!(name);
            let purpose = description
                .split(". ")
                .next()
                .unwrap_or_default()
                .trim_end_matches('.');
            Some(Arc::new(Turn {
                schema: Schema::try_from(schema).map_err(anyhow::Error::from)?,
                instruction: format!(
                    "Call `{name}` now ({purpose}). Reply with only its arguments, as one JSON object."
                ),
            }))
        } else {
            None
        };
        Ok(Self { option, named })
    }
}

/// The available tools and immutable, request-specific turn schemas. Directive
/// and language substitutions are completed before preparing these schemas.
pub(super) struct Turns {
    declarations: String,
    free: Turn,
    // Present keys are available tools; only tools that can be forced need
    // a second schema (mental-model and observation searches, recall, and done).
    named: HashMap<ToolName, Option<Arc<Turn>>>,
}

impl Turns {
    pub fn new(tools: Vec<Cow<'static, ToolDefinition>>) -> Result<Self> {
        let declarations = serde_json::to_string_pretty(&tools).map_err(anyhow::Error::from)?;
        let mut named = HashMap::with_capacity(tools.len());
        let mut options = Vec::with_capacity(tools.len());
        for tool in tools {
            if let Some(prepared) = &tool.prepared {
                options.push(prepared.option.clone());
                named.insert(tool.name, prepared.named.clone());
            } else {
                let tool = tool.into_owned();
                let prepared =
                    PreparedTool::new(tool.name, &tool.description, closed(tool.parameters))?;
                options.push(prepared.option);
                named.insert(tool.name, prepared.named);
            }
        }
        Self::assemble(declarations, named, options)
    }

    #[cfg(test)]
    pub(super) fn new_materialized(tools: Vec<ToolDefinition>) -> Result<Self> {
        let declarations = serde_json::to_string_pretty(&tools).map_err(anyhow::Error::from)?;
        let mut named = HashMap::with_capacity(tools.len());
        let mut options = Vec::with_capacity(tools.len());
        for tool in tools {
            let schema = tool.prepared.as_ref().map_or_else(
                || closed(tool.parameters),
                |prepared| prepared.option["properties"]["arguments"].clone(),
            );
            let prepared = PreparedTool::new(tool.name, &tool.description, schema)?;
            options.push(prepared.option);
            named.insert(tool.name, prepared.named);
        }
        Self::assemble(declarations, named, options)
    }

    fn assemble(
        declarations: String,
        named: HashMap<ToolName, Option<Arc<Turn>>>,
        options: Vec<Value>,
    ) -> Result<Self> {
        let mut schema = json!({"type":"object","properties":{"call":{"anyOf":[]}},"required":["call"],"additionalProperties":false,"title":"next_call"});
        schema["properties"]["call"]["anyOf"] = Value::Array(options);
        let free = Turn {
            schema: Schema::try_from(schema).map_err(anyhow::Error::from)?,
            instruction: "Decide your next step: call exactly ONE of the declared functions. Reply with one JSON object, {\"call\": {\"name\": <function name>, \"arguments\": {...}}}.".into(),
        };
        Ok(Self {
            declarations,
            free,
            named,
        })
    }

    pub fn append_declarations(&self, system: &mut String) {
        system.push_str("\n\n## Functions\n\nYou act by calling these functions:\n\n");
        system.push_str(&self.declarations);
    }

    pub fn turn(&self, forced: Option<ToolName>) -> Result<(&Schema, &str)> {
        let turn = if let Some(name) = forced {
            self.named
                .get(&name)
                .and_then(Option::as_deref)
                .ok_or_else(|| {
                    Error::Other(anyhow::anyhow!(
                        "Forced reflect function unavailable: {name}"
                    ))
                })?
        } else {
            &self.free
        };
        Ok((&turn.schema, &turn.instruction))
    }

    pub fn decode(
        &self,
        response: CompletionResponse,
        forced: Option<ToolName>,
    ) -> std::result::Result<Vec<Call>, (Error, String)> {
        let (text, native) = into_reply_parts(response);
        self.decode_parts(&text, native, forced)
            .map_err(|error| (error, text))
    }

    fn decode_parts(
        &self,
        text: &str,
        native: Vec<ToolCall>,
        forced: Option<ToolName>,
    ) -> Result<Vec<Call>> {
        let calls: Vec<Call> = if text.trim().is_empty() && !native.is_empty() {
            // Some providers emit native calls even on schema-constrained turns.
            // Rig has already parsed their arguments and handles provider IDs.
            native
                .into_iter()
                .map(|call| {
                    if call.function.invalid_arguments.is_some() {
                        return Err(Error::Upstream(
                            "Reflect tool arguments must be an object".into(),
                        ));
                    }
                    let name = ToolName::deserialize(serde::de::value::StrDeserializer::<
                        serde::de::value::Error,
                    >::new(
                        call.function.name.as_str()
                    ))
                    .map_err(|_| {
                        Error::Upstream(format!(
                            "Reflect tool {} is unavailable on this turn",
                            call.function.name
                        ))
                    })?;
                    Ok(Call {
                        name,
                        arguments: call.function.arguments,
                    })
                })
                .collect::<Result<_>>()?
        } else {
            let mut value: Value = serde_json::from_str(text)
                .map_err(|_| Error::Upstream("Reflect tool reply is not valid JSON".into()))?;
            if let Some(call) = value
                .as_object_mut()
                .and_then(|fields| fields.shift_remove("call"))
            {
                let call = if let Value::String(encoded) = call {
                    serde_json::from_str(&encoded)
                        .map_err(|_| Error::Upstream("Invalid reflect call envelope".into()))?
                } else {
                    call
                };
                vec![serde_json::from_value(call).map_err(|_| {
                    Error::Upstream(
                        "Reflect tool reply requires a name and arguments object".into(),
                    )
                })?]
            } else if let Some(name) = forced {
                let Value::Object(arguments) = value else {
                    return Err(Error::Upstream(
                        "Reflect tool arguments must be an object".into(),
                    ));
                };
                if matches!(
                    name,
                    ToolName::SearchMentalModels | ToolName::SearchObservations | ToolName::Recall
                ) && !arguments.contains_key("query")
                {
                    return Err(Error::Upstream(
                        "Reflect search reply requires a query".into(),
                    ));
                }
                vec![Call { name, arguments }]
            } else {
                return Err(Error::Upstream(
                    "Reflect tool reply names no function".into(),
                ));
            }
        };
        if calls.is_empty() || calls.len() > 8 {
            return Err(Error::Upstream("Invalid reflect tool call count".into()));
        }
        calls
            .into_iter()
            .map(|mut call| {
                if forced.is_some_and(|name| name != call.name)
                    || !self.named.contains_key(&call.name)
                {
                    return Err(Error::Upstream(format!(
                        "Reflect tool {} is unavailable on this turn",
                        call.name
                    )));
                }
                call.arguments.retain(|_, value| !value.is_null());
                Ok(call)
            })
            .collect()
    }
}

/// Move text out of Rig's canonical response, joining multiple text parts in
/// exactly the order used by `CompletionResponse::text`.
fn into_reply_parts(response: CompletionResponse) -> (String, Vec<ToolCall>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    for part in response.choice {
        match part {
            AssistantContent::Text(part) if text.is_empty() => text = part.text,
            AssistantContent::Text(part) => text.push_str(&part.text),
            AssistantContent::ToolCall(call) => calls.push(call),
            _ => {}
        }
    }
    (text, calls)
}

pub(super) fn into_reply_text(response: CompletionResponse) -> String {
    into_reply_parts(response).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig_core::completion::{
        Usage,
        message::{CallId, Origin, Text, ToolFunction},
    };

    fn response(choice: Vec<AssistantContent>) -> CompletionResponse {
        CompletionResponse::new(
            choice,
            Usage::default(),
            Origin::new("test", "test", "test"),
            Value::Null,
        )
    }

    fn done_turn() -> Turns {
        Turns::new(vec![Cow::Owned(ToolDefinition {
            name: ToolName::Done,
            description: "Finish.".to_owned(),
            parameters: json!({"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}),
            prepared: None,
        })]).unwrap()
    }

    #[test]
    fn owned_reply_text_and_native_arguments_keep_allocations() {
        let text = "answer".repeat(100);
        let pointer = text.as_ptr();
        let actual = into_reply_text(response(vec![AssistantContent::Text(Text::new(text))]));
        assert_eq!(actual.as_ptr(), pointer);

        let function = ToolFunction::new(
            rig_core::completion::message::ToolName::new("done").unwrap(),
            json!({"answer":"native".repeat(100),"unused":null}),
        );
        let pointer = function.arguments["answer"].as_str().unwrap().as_ptr();
        let calls = done_turn()
            .decode(
                response(vec![AssistantContent::ToolCall(ToolCall::new(
                    CallId::from_wire("call"),
                    function,
                ))]),
                Some(ToolName::Done),
            )
            .unwrap();
        assert_eq!(
            calls[0].arguments["answer"].as_str().unwrap().as_ptr(),
            pointer
        );
        assert!(!calls[0].arguments.contains_key("unused"));
    }

    #[test]
    fn malformed_text_replays_exact_joined_content_and_text_precedes_native() {
        let invalid = response(vec![
            AssistantContent::Text(Text::new("bad ")),
            AssistantContent::Text(Text::new("JSON")),
        ]);
        let original = invalid.text();
        let (_, replay) = done_turn().decode(invalid, None).unwrap_err();
        assert_eq!(replay, original);
        let native = ToolCall::new(
            CallId::from_wire("call"),
            ToolFunction::new(
                rig_core::completion::message::ToolName::new("done").unwrap(),
                json!({"answer":"native"}),
            ),
        );
        let parts = vec![
            AssistantContent::Text(Text::new("{\"answer\":")),
            AssistantContent::ToolCall(native),
            AssistantContent::Text(Text::new("\"text\"}")),
        ];
        let calls = done_turn()
            .decode(response(parts), Some(ToolName::Done))
            .unwrap();
        assert_eq!(calls[0].arguments["answer"], "text");
    }
}

#[cfg(test)]
#[path = "protocol_golden.rs"]
mod golden;
