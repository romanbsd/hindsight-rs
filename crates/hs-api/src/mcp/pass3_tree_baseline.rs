//! Prior JSON tree projection for release comparisons.
use crate::{ApiResult, models::trigger_response};
use hs_core::{Error, time::isoformat_utc};
use hs_store::{KnowledgePage, ModelRead};
use serde_json::{Value, json};
use std::collections::HashMap;

fn node_response(node: &KnowledgePage, model: Option<&ModelRead>) -> Value {
    json!({"id":node.id,"kind":node.kind,"name":node.name,"parent_id":node.parent_id,"mental_model_id":node.mental_model_id,"managed":node.managed,"description":model.and_then(|m|m.source_query.as_deref()),"tags":model.map_or(&[][..],|m|m.tags.as_slice()),"timestamp":isoformat_utc(model.map_or(node.updated_at,|m|m.last_refreshed_at)),"is_stale":model.and_then(|m|m.is_stale),"last_refresh_failed_at":model.and_then(|m|m.last_refresh_failed_at).map(isoformat_utc),"trigger":trigger_response(model.and_then(|m|m.trigger.clone())),"children":[]})
}
fn nested_children(
    by_parent: &mut HashMap<String, Vec<KnowledgePage>>,
    nodes: Vec<KnowledgePage>,
    models: &HashMap<String, ModelRead>,
    depth: usize,
) -> ApiResult<Vec<Value>> {
    if nodes.is_empty() {
        return Ok(Vec::new());
    }
    if depth > 128 {
        return Err(Error::BadRequest("Page tree exceeds maximum nesting depth".into()).into());
    }
    nodes
        .into_iter()
        .map(|node| {
            let mut value = node_response(
                &node,
                node.mental_model_id.as_ref().and_then(|id| models.get(id)),
            );
            let children = by_parent.remove(&node.id).unwrap_or_default();
            value["children"] =
                Value::Array(nested_children(by_parent, children, models, depth + 1)?);
            Ok(value)
        })
        .collect()
}
pub(crate) fn nested_nodes(
    nodes: Vec<KnowledgePage>,
    models: &HashMap<String, ModelRead>,
) -> ApiResult<Vec<Value>> {
    let mut by_parent = HashMap::<String, Vec<KnowledgePage>>::new();
    let mut roots = Vec::new();
    let ids: std::collections::HashSet<_> = nodes.iter().map(|node| node.id.clone()).collect();
    for node in nodes {
        if let Some(parent) = node.parent_id.as_ref().filter(|id| ids.contains(*id)) {
            by_parent.entry(parent.clone()).or_default().push(node);
        } else {
            roots.push(node);
        }
    }
    nested_children(&mut by_parent, roots, models, 0)
}
