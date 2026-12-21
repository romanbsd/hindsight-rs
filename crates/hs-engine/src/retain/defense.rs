//! Apply defense before data reaches extraction or durable task payloads (D-102).
use super::{
    Content, MemoryEngine, RetainGroup, RetainItem, RetainRequestScope, normalize_content,
};
use crate::ext::{DefenseDecision, DefenseInput, ScreenedText};
use hs_core::{
    Error, Result,
    config::HindsightConfig,
    defense::{DefenseAction, DefensePolicy},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashSet;

// A window can cross document boundaries. Individual large items still fit in
// their own window and use the same bounded CPU pool.
const MAX_SCREEN_ITEMS: usize = 1024;
const MAX_SCREEN_BYTES: usize = 4 * hs_core::cpu::CPU_WORK_BYTES;

#[derive(Serialize)]
struct DefenseEvent {
    document_id: String,
    #[serde(flatten)]
    decision: DefenseDecision,
}
#[derive(Default)]
struct Decisions {
    events: Vec<(&'static str, DefenseEvent)>,
    violations: Vec<(usize, Value)>,
    blocked: HashSet<usize>,
}

impl Decisions {
    fn apply(
        &mut self,
        window: Vec<(&str, &mut (usize, RetainItem))>,
        decisions: Vec<Result<ScreenedText>>,
    ) -> Result<()> {
        let expected = window.len();
        let returned = decisions.len();
        if returned > expected {
            return Err(anyhow::anyhow!("Memory defense returned too many decisions").into());
        }
        for ((id, (index, item)), screened) in window.into_iter().zip(decisions) {
            let ScreenedText { text, decision } = screened?;
            let action = decision.action;
            if action == DefenseAction::Block {
                self.blocked.insert(*index);
                self.violations.push((
                    *index,
                    json!({
                        "index": index, "detector": decision.detector, "message": decision.message,
                    }),
                ));
            }
            if action != DefenseAction::Allow {
                self.events.push((
                    action.as_str(),
                    DefenseEvent {
                        document_id: item.document_id.as_deref().unwrap_or(id).to_owned(),
                        decision,
                    },
                ));
            }
            if action != DefenseAction::Block {
                let text = text
                    .ok_or_else(|| anyhow::anyhow!("Memory defense returned no retained text"))?;
                // Custom detector replacements can contain control characters.
                item.content = Content::Text(if action == DefenseAction::Redact {
                    super::clean(text)
                } else {
                    text
                });
            }
        }
        if returned < expected {
            return Err(anyhow::anyhow!("Memory defense returned an incomplete batch").into());
        }
        Ok(())
    }

    fn finish(mut self, groups: &mut Vec<RetainGroup>) -> Result<()> {
        if !self.blocked.is_empty() {
            for (_, items) in groups.iter_mut() {
                items.retain(|(index, _)| !self.blocked.contains(index));
            }
            groups.retain(|(_, items)| !items.is_empty());
        }
        if groups.is_empty() && !self.violations.is_empty() {
            self.violations.sort_by_key(|(index, _)| *index);
            return Err(Error::Validation(json!({
                "violations": self.violations.into_iter().map(|(_, value)| value).collect::<Vec<_>>()
            })));
        }
        Ok(())
    }
}

impl MemoryEngine {
    pub(super) async fn screen_retain_groups(
        &self,
        mut groups: Vec<RetainGroup>,
        request: &RetainRequestScope<'_>,
        config: &HindsightConfig,
    ) -> Result<Vec<RetainGroup>> {
        let policy = DefensePolicy::parse_object(config.memory_defense.as_ref())?;
        if !policy.enabled {
            for (_, items) in &mut groups {
                for (_, item) in items {
                    request.ctx.check_cancelled()?;
                    normalize_content(&mut item.content)?;
                }
            }
            return Ok(groups);
        }
        let mut decisions = Decisions::default();
        let result = self
            .screen_windows(&mut groups, request, &policy, &mut decisions)
            .await;
        // Preserve already detected events even if a later window is invalid or cancelled.
        if let Err(error) = self
            .store
            .queue_memory_defense_events(
                request.schema,
                request.bank,
                &decisions.events,
                request.operation,
            )
            .await
        {
            tracing::warn!(%error, "Memory defense webhooks could not be queued");
        }
        if config.audit_log_enabled && crate::audit::allowed(config, "memory_defense") {
            let now = jiff::Timestamp::now();
            for (_, event) in &decisions.events {
                let record=hs_store::AuditRecord {id:uuid::Uuid::new_v4(), action:"memory_defense".into(), transport:"system".into(), bank_id:Some(request.bank.into()),started_at:now,ended_at:Some(now),request:None,response:None,metadata:json!({"action":event.decision.action,"detector":event.decision.detector,"document_id":event.document_id,"matched_types":event.decision.matched_types,"message":event.decision.message}).as_object().cloned().unwrap_or_default()};
                let _ = self.store.enqueue_audit(request.schema, &record);
            }
        }
        result?;
        decisions.finish(&mut groups)?;
        Ok(groups)
    }

    async fn screen_windows(
        &self,
        groups: &mut [RetainGroup],
        request: &RetainRequestScope<'_>,
        policy: &DefensePolicy,
        decisions: &mut Decisions,
    ) -> Result<()> {
        let mut items = groups.iter_mut().flat_map(|(id, items)| {
            let id = id.as_str();
            items.iter_mut().map(move |item| (id, item))
        });
        loop {
            let mut window = Vec::new();
            let mut bytes = 0usize;
            let mut normalization_error = None;
            for (id, entry) in items.by_ref().take(MAX_SCREEN_ITEMS) {
                // Screen exactly the text that will be persisted (D-102).
                if let Err(error) = request
                    .ctx
                    .check_cancelled()
                    .and_then(|()| normalize_content(&mut entry.1.content))
                {
                    normalization_error = Some(error);
                    break;
                }
                if let Content::Text(text) = &entry.1.content {
                    bytes = bytes.saturating_add(text.len());
                }
                window.push((id, entry));
                if bytes >= MAX_SCREEN_BYTES {
                    break;
                }
            }
            if window.is_empty() {
                return normalization_error.map_or(Ok(()), Err);
            }
            let inputs = window
                .iter_mut()
                .map(|(_, (_, item))| {
                    let Content::Text(text) =
                        std::mem::replace(&mut item.content, Content::Text(String::new()))
                    else {
                        unreachable!("normalize_content produced text");
                    };
                    DefenseInput {
                        document_id: item.document_id.as_deref(),
                        tags: item.tags.as_deref().unwrap_or_default(),
                        text,
                    }
                })
                .collect();
            let screened = self
                .defense
                .screen_batch(policy, request.bank, inputs, request.ctx)
                .await;
            decisions.apply(window, screened)?;
            if let Some(error) = normalization_error {
                return Err(error);
            }
        }
    }
}

#[cfg(test)]
mod pass3_bench {
    use super::*;
    use crate::ext::{MemoryDefense, RegexDefense};
    use hs_core::RequestContext;
    use std::{sync::Arc, time::Instant};

    #[tokio::test]
    #[ignore = "release benchmark"]
    async fn doc13_pass3_benchmark_screen_windows() {
        let defense = RegexDefense::new(Arc::new(tokio::sync::Semaphore::new(1)));
        let policy = DefensePolicy::parse(Some(
            &json!({"enabled":true,"rules":[{"on":"sensitive_data","action":"block"}]}),
        ))
        .unwrap();
        let ctx = RequestContext::default();
        let sample = format!(
            "{} ghp_{}",
            "A fixture note with project details. ".repeat(9),
            "A".repeat(36)
        );
        let count = MAX_SCREEN_ITEMS + 64;
        let mut times = [vec![], vec![]];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                let limit = if new {
                    MAX_SCREEN_ITEMS.min((MAX_SCREEN_BYTES / sample.len()).max(1))
                } else {
                    count
                };
                for start_index in (0..count).step_by(limit) {
                    let inputs = (start_index..(start_index + limit).min(count))
                        .map(|_| DefenseInput {
                            document_id: None,
                            text: sample.clone(),
                            tags: &[],
                        })
                        .collect();
                    let results = defense.screen_batch(&policy, "bank", inputs, &ctx).await;
                    assert!(results.into_iter().all(|result| {
                        let result = result.unwrap();
                        result.decision.action == DefenseAction::Block && result.text.is_none()
                    }));
                }
                times[usize::from(new)].push(start.elapsed());
            }
        }
        for sample in &mut times {
            sample.sort_unstable();
        }
        eprintln!(
            "doc13 pass3 14 {count} blocked items: {:?} -> {:?}; maximum results {count} -> {MAX_SCREEN_ITEMS}; discarded original text {} -> 0 bytes",
            times[0][3],
            times[1][3],
            count * sample.len()
        );
    }
}
