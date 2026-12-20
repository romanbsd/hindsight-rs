//! Read-only extraction using the retain pipeline's chunking and model normalization.

use super::{
    ChunkPrompt, Content, Extractor, Item, MemoryBudget, MemoryEngine, RetainItem, RetainProfile,
    TimestampArg, item_zone, merge_usage, plan, positive, sanitize_item,
};
use hs_core::{
    Error, RequestContext, Result,
    config::{EntityLabels, HindsightConfig, apply_strategy},
    types::{FactType, TokenUsage},
};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Request-scoped extraction overrides. These never change the bank's configuration.
#[derive(Debug, Deserialize, Serialize)]
pub struct DryRunExtractRequest {
    pub content: Content,
    pub context: Option<String>,
    pub timestamp: Option<String>,
    pub strategy: Option<String>,
    pub retain_mission: Option<String>,
    pub retain_extraction_mode: Option<String>,
    pub retain_custom_instructions: Option<String>,
    pub retain_extract_causal_links: Option<bool>,
    pub retain_chunk_size: Option<i64>,
    pub entity_labels: Option<EntityLabels>,
    pub entities_allow_free_form: Option<bool>,
    pub llm_output_language: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ExtractedFact {
    pub text: String,
    pub fact_type: FactType,
    pub occurred_start: Option<String>,
    pub occurred_end: Option<String>,
    pub entities: Vec<String>,
    pub chunk_index: usize,
    pub attachments: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct ExtractionChunk {
    pub text: String,
    pub fact_count: usize,
}

#[derive(Debug, Default, Serialize)]
pub struct DryRunExtractionResult {
    pub facts: Vec<ExtractedFact>,
    pub chunks: Vec<ExtractionChunk>,
    pub usage: TokenUsage,
}

impl DryRunExtractRequest {
    fn prepare(
        self,
        base: &HindsightConfig,
        model_disabled: bool,
    ) -> Result<(HindsightConfig, RetainItem)> {
        let mut config = apply_strategy(base, self.strategy.as_deref())?;
        if model_disabled {
            config.retain_extraction_mode = "chunks".into();
        }
        if let Some(mode) = self.retain_extraction_mode {
            if !matches!(
                mode.as_str(),
                "concise" | "verbose" | "custom" | "verbatim" | "chunks"
            ) {
                return Err(Error::BadRequest("Invalid retain extraction mode".into()));
            }
            config.retain_extraction_mode = mode;
        }
        if let Some(value) = self.retain_mission {
            config.retain_mission = Some(value);
        }
        if let Some(value) = self.retain_custom_instructions {
            config.retain_custom_instructions = Some(value);
        }
        if let Some(value) = self.retain_extract_causal_links {
            config.retain_extract_causal_links = value;
        }
        if let Some(value) = self.retain_chunk_size {
            config.retain_chunk_size = value;
        }
        if let Some(value) = self.entity_labels {
            config.entity_labels = Some(value);
        }
        if let Some(value) = self.entities_allow_free_form {
            config.entities_allow_free_form = value;
        }
        if let Some(value) = self.llm_output_language {
            config.llm_output_language = Some(value);
        }
        let input = sanitize_item(RetainItem {
            content: self.content,
            timestamp: self.timestamp.map_or(TimestampArg::Unset, TimestampArg::At),
            context: self.context,
            metadata: None,
            document_id: None,
            entities: None,
            resolve_entities: true,
            tags: None,
            observation_scopes: None,
            strategy: self.strategy,
            update_mode: None,
        })?;
        Ok((config, input))
    }
}

impl MemoryEngine {
    /// Extract facts without embeddings, entity resolution, or persistence.
    /// # Errors
    /// Invalid options, provider failures and cancellation are propagated.
    pub async fn extract_dry_run(
        &self,
        bank: &str,
        request: DryRunExtractRequest,
        ctx: &RequestContext,
    ) -> Result<DryRunExtractionResult> {
        let ctx = self.context(ctx);
        let base = self.resolver.resolve(bank, &ctx).await?;
        let (config, input) = request.prepare(&base, self.models.retain.model().is_none())?;
        let zone = item_zone(&config, &input.timestamp)?;
        let at = input.timestamp.resolve(Timestamp::now(), &zone)?;
        let budget = MemoryBudget::new(
            positive(config.retain_memory_budget_mb, "RETAIN_MEMORY_BUDGET_MB")?
                .saturating_mul(1024 * 1024),
        );
        let profile = Arc::new(RetainProfile::build(Arc::new(config), false)?);
        let items: Arc<[Item]> = Arc::from([Item::new(0, input, profile, zone, at, &[])?]);
        let chunk_input = items.clone();
        let chunks =
            hs_core::cpu::bounded_cpu_if_large(&self.cpu_slots, items[0].text().len(), move || {
                plan::chunk_text(chunk_input[0].text(), &chunk_input[0])
            })
            .await??;
        for chunk in &chunks {
            budget.charge(chunk.len())?;
        }
        let extractor = Extractor {
            model: &self.models.retain,
            permits: &self.llm_slots,
            ctx: &ctx,
            budget: &budget,
            cpu_slots: &self.cpu_slots,
        };
        let mut result = DryRunExtractionResult::default();
        for (index, text) in chunks.iter().enumerate() {
            ctx.check_cancelled()?;
            let prompt = ChunkPrompt {
                text,
                index,
                total: chunks.len(),
                before: index
                    .checked_sub(1)
                    .and_then(|i| chunks.get(i))
                    .map_or("", String::as_str),
                after: chunks.get(index + 1).map_or("", String::as_str),
            };
            let (facts, usage, mut reservation) = extractor.extract(&prompt, &items, 0, at).await?;
            merge_usage(&mut result.usage, usage);
            result.chunks.push(ExtractionChunk {
                text: text.clone(),
                fact_count: facts.len(),
            });
            for fact in facts {
                let bytes = fact.owned_bytes();
                reservation.release(bytes);
                budget.charge(bytes)?;
                result.facts.push(ExtractedFact {
                    text: fact.text,
                    fact_type: fact.kind,
                    occurred_start: fact.start.map(hs_core::time::isoformat_utc),
                    occurred_end: fact.end.map(hs_core::time::isoformat_utc),
                    entities: fact
                        .entities
                        .into_iter()
                        .map(|entity| entity.text)
                        .collect(),
                    chunk_index: index,
                    attachments: Vec::new(),
                });
            }
        }
        Ok(result)
    }
}
