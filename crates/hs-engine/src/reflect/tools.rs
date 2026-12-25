use std::collections::{HashMap, HashSet};

use hs_core::{
    Error, Result,
    config::HindsightConfig,
    cpu::{CPU_WORK_BYTES, bounded_cpu, charge},
    types::{FactType, JsonObject},
};
use hs_store::{
    ReflectExpansion, ReflectExpansions, ReflectPage, ReflectPageQuery, ReflectPageRead,
    ReflectSourceBudget, Schema, recall::RecallFilter,
};
use serde_json::{Value, json};

use super::{
    MentalModelEvidence, ReflectFact, ReflectRequest,
    evidence::{
        Evidence, PageRow, PrimaryFacts, PrimaryRows, SourceFacts, ToolOutput, canonical_uuid,
        compact_fact, compact_fact_owned, ids,
    },
    protocol::{Call, ToolName},
};
use crate::{
    MemoryEngine,
    recall::{ChunkIncludeOptions, IncludeOptions, RecallRequest, SourceFactsIncludeOptions},
};

#[derive(Clone, Copy)]
pub(super) struct Limits {
    recall: i64,
    chunks: i64,
    observations: i64,
    pages: i64,
    pub entities: bool,
    source_facts: Option<SourceFactsIncludeOptions>,
}

impl Limits {
    pub fn new(request: &ReflectRequest, config: &HindsightConfig) -> Result<Self> {
        let defaults = config.reflect_default_options.as_ref();
        let integer = |name, value: Option<i64>, shipped| {
            let value = value
                .or_else(|| defaults.and_then(|d| d.get(name)).and_then(Value::as_i64))
                .unwrap_or(shipped);
            if value > 0 {
                Ok(value)
            } else {
                Err(Error::BadRequest(format!("{name} must be positive")))
            }
        };
        Ok(Self {
            recall: integer(
                "recall_max_tokens",
                request.recall_max_tokens,
                config.recall_max_tokens,
            )?,
            chunks: integer(
                "recall_chunks_max_tokens",
                request.recall_chunks_max_tokens,
                config.recall_chunks_max_tokens,
            )?,
            observations: integer(
                "reflect_search_observations_max_tokens",
                request.reflect_search_observations_max_tokens,
                5000,
            )?,
            pages: integer(
                "reflect_search_mental_models_max_tokens",
                request.reflect_search_mental_models_max_tokens,
                6000,
            )?,
            entities: request
                .reflect_search_observations_include_entities
                .or_else(|| {
                    defaults
                        .and_then(|d| d.get("reflect_search_observations_include_entities"))
                        .and_then(Value::as_bool)
                })
                .unwrap_or(true),
            source_facts: (config.reflect_source_facts_max_tokens >= 0).then_some({
                SourceFactsIncludeOptions {
                    max_tokens: if config.reflect_source_facts_max_tokens == 0 {
                        -1
                    } else {
                        config.reflect_source_facts_max_tokens
                    },
                    max_tokens_per_observation: -1,
                }
            }),
        })
    }
}

pub(super) struct Tools<'a> {
    pub engine: &'a MemoryEngine,
    pub ctx: &'a hs_core::RequestContext,
    pub knowledge_vision: bool,
    pub bank: &'a str,
    pub schema: &'a Schema<'a>,
    pub config: &'a HindsightConfig,
    pub request: &'a ReflectRequest,
    pub filter: &'a RecallFilter,
    pub recall_types: Vec<FactType>,
    pub queries: crate::engine::QueryAnalysis,
    pub limits: Limits,
    pub pending: i64,
}

/// Only arguments actually consumed by a read participate in batch equality.
/// Keep the original `Call` for replay and tracing (D-084).
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
pub(super) enum Retrieval<'a> {
    Search {
        query: &'a str,
        observations: bool,
        tokens: i64,
        chunks: Option<i64>,
    },
    SearchPages {
        query: &'a str,
        limit: i64,
        tokens: i64,
    },
    ReadPages {
        ids: Vec<String>,
        tokens: i64,
    },
    Expand {
        ids: Vec<String>,
        documents: bool,
        tokens: i64,
    },
}

fn tool_error(name: ToolName, error: Error) -> Error {
    match error {
        Error::Cancelled
        | Error::Replan
        | Error::ProviderDeferred { .. }
        | Error::ProviderAuth { .. }
        | Error::ProviderContentPolicy
        | Error::Overloaded(_) => error,
        other => {
            Error::Other(anyhow::Error::new(other).context(super::ReflectRetrievalFailure(name)))
        }
    }
}

impl Tools<'_> {
    pub fn prepare<'a>(&self, call: &'a Call, ceiling: i64) -> Result<Retrieval<'a>> {
        let include_chunks = self.config.store_document_text
            && self
                .request
                .recall_include_chunks
                .unwrap_or(self.config.recall_include_chunks);
        Retrieval::prepare(call, ceiling, self.limits, include_chunks)
            .map_err(|error| tool_error(call.name, error))
    }

    pub async fn execute(
        &self,
        call: &Retrieval<'_>,
        name: ToolName,
        terminal: bool,
    ) -> Result<ToolOutput> {
        let result = match call {
            Retrieval::Search {
                query,
                observations,
                tokens,
                chunks,
            } => self.search(query, *observations, *tokens, *chunks).await,
            Retrieval::SearchPages {
                query,
                limit,
                tokens,
            } => self.search_pages(query, *limit, *tokens).await,
            Retrieval::ReadPages { ids, tokens } => self.read_pages(ids, *tokens).await,
            Retrieval::Expand {
                ids,
                documents,
                tokens,
            } => self.expand(ids, *documents, *tokens, terminal).await,
        };
        result.map_err(|error| tool_error(name, error))
    }

    fn recall_request(&self, query: &str) -> RecallRequest {
        RecallRequest {
            budget: self.request.budget,
            prefer_observations: Some(false),
            ..RecallRequest::new(query)
        }
    }

    async fn search(
        &self,
        query: &str,
        observations: bool,
        tokens: i64,
        chunks: Option<i64>,
    ) -> Result<ToolOutput> {
        let mut request = self.recall_request(query);
        request.max_tokens = tokens;
        let types = if observations {
            vec![FactType::Observation]
        } else {
            self.recall_types.clone()
        };
        request.include = IncludeOptions {
            entities: (!observations || self.limits.entities).then(Default::default),
            chunks: chunks.map(|max_tokens| ChunkIncludeOptions { max_tokens }),
            source_facts: if observations {
                self.limits.source_facts
            } else {
                None
            },
        };
        let response = if types.is_empty() {
            crate::recall::RecallResponse::default()
        } else {
            self.engine
                .recall_for_reflect(
                    crate::recall::RecallScope {
                        schema: self.schema,
                        bank: self.bank,
                        config: self.config,
                        filter: self.filter,
                        queries: Some(&self.queries),
                    },
                    request,
                    types,
                )
                .await?
        };
        let mut output = Self::search_output_bounded(
            &self.engine.cpu_slots,
            query,
            observations,
            response,
            self.request.include.facts.is_some(),
            self.pending,
        )
        .await?;
        if !observations && !self.request.abstain {
            self.add_linked_documents(query, tokens, &mut output)
                .await?;
        }
        Ok(output)
    }

    async fn add_linked_documents(
        &self,
        query: &str,
        tokens: i64,
        output: &mut ToolOutput,
    ) -> Result<()> {
        // D-108: linked search contributes bounded text and source metadata to reasoning.
        if self.config.enable_kb
            && let Some(banks) = self.config.knowledge_banks.as_ref()
        {
            // Linked reads are on the caller's behalf, even if the memory recall
            // itself is an internal sub-operation.
            let caller = self.ctx.derive(|ctx| {
                ctx.internal = false;
                ctx.sub_operation = true;
            });
            let mut documents = Vec::new();
            let mut remaining = usize::try_from(tokens).unwrap_or_default();
            for bank in banks {
                if remaining == 0 {
                    break;
                }
                let mut query = crate::knowledge::KnowledgeSearch {
                    query: Some(query.to_owned()),
                    budget: match self.config.reflect_kb_search_budget.as_str() {
                        "low" => hs_core::types::Budget::Low,
                        "high" => hs_core::types::Budget::High,
                        _ => hs_core::types::Budget::Mid,
                    },
                    media_types: self.config.reflect_kb_search_media_types.clone(),
                    max_tokens: remaining.min(1_000_000),
                    ..Default::default()
                };
                if self.config.reflect_kb_search_apply_tags {
                    query.tags = Some(self.filter.tags.tags.clone());
                    query.tags_match = self.filter.tags.mode;
                    query.tag_groups = Some(self.filter.tags.groups.clone());
                }
                match self.engine.search_knowledge(bank, query, &caller).await {
                    Ok(value) => {
                        if let Some(hits) = value.get("results").and_then(Value::as_array) {
                            for hit in hits {
                                let mut doc = serde_json::Map::new();
                                for field in [
                                    "document_id",
                                    "page",
                                    "start_ms",
                                    "end_ms",
                                    "media_type",
                                    "text",
                                ] {
                                    if let Some(value) = hit.get(field).filter(|v| !v.is_null()) {
                                        doc.insert(field.into(), value.clone());
                                    }
                                }
                                if let Some(source) = hit
                                    .get("filename")
                                    .filter(|v| !v.is_null())
                                    .or_else(|| hit.get("document_id"))
                                {
                                    doc.insert("source".into(), source.clone());
                                }
                                self.attach_knowledge_picture(bank, hit, &caller, &mut doc, output)
                                    .await?;
                                let charge = doc
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .map_or(30, |text| self.config.tokenizer_encoding.count(text));
                                remaining = remaining.saturating_sub(charge);
                                documents.push(Value::Object(doc));
                            }
                        }
                    }
                    Err(Error::Cancelled) => return Err(Error::Cancelled),
                    Err(error) => tracing::warn!(%bank, %error, "Linked knowledge search skipped"),
                }
            }
            if !documents.is_empty() {
                output.data.insert("documents_note".into(),json!("These documents come from the knowledge banks linked to this memory bank: authoritative product documentation. When a document and a memory disagree, the document is right; answer from the document and say the memory is outdated."));
                output.data.insert("documents".into(), json!(documents));
            }
        }
        Ok(())
    }
    async fn attach_knowledge_picture(
        &self,
        bank: &str,
        hit: &Value,
        caller: &hs_core::RequestContext,
        doc: &mut serde_json::Map<String, Value>,
        output: &mut ToolOutput,
    ) -> Result<()> {
        let image_limit = usize::try_from(self.config.reflect_kb_search_max_images)
            .unwrap_or_default()
            .min(super::history::MAX_KNOWLEDGE_PICTURES);
        if self.knowledge_vision
            && self.config.reflect_kb_search_images
            && output.knowledge_pictures.len() < image_limit
            && hit.get("passage_url").is_some_and(|url| !url.is_null())
            && hit
                .get("media_type")
                .and_then(Value::as_str)
                .is_some_and(|kind| matches!(kind, "document" | "image"))
            && let Some(id) = hit.get("document_id").and_then(Value::as_str)
            && let Some(index) = hit
                .get("index")
                .and_then(Value::as_i64)
                .and_then(|index| i32::try_from(index).ok())
        {
            match self.engine.knowledge_picture(bank, id, index, caller).await {
                Ok(Some(jpeg)) if jpeg.len() <= 2 * 1024 * 1024 => {
                    let label = format!("Knowledge picture {bank}/{id}/{index}");
                    doc.insert("picture".into(), json!(label));
                    output
                        .knowledge_pictures
                        .push(super::history::KnowledgePicture {
                            label,
                            jpeg: jpeg.into(),
                        });
                }
                Err(Error::Cancelled) => return Err(Error::Cancelled),
                Err(error) => tracing::warn!(%bank, %error, "Knowledge picture skipped"),
                Ok(_) => {}
            }
        }
        Ok(())
    }
    async fn search_output_bounded(
        slots: &std::sync::Arc<tokio::sync::Semaphore>,
        query: &str,
        observations: bool,
        response: crate::recall::RecallResponse,
        citations: bool,
        pending: i64,
    ) -> Result<ToolOutput> {
        let mut remaining = CPU_WORK_BYTES - 1;
        // Fact rows and source facts remain typed until presentation. Only
        // chunk/date indexing and the small surrounding JSON are built here.
        let fits = charge(&mut remaining, query.len())
            && response
                .chunks
                .iter()
                .flatten()
                .all(|(id, _)| charge(&mut remaining, id.len().saturating_add(64)))
            && response.chunks.as_ref().is_none_or(|chunks| {
                chunks.is_empty()
                    || response.results.iter().all(|fact| {
                        charge(
                            &mut remaining,
                            32usize.saturating_add(fact.chunk_id.as_ref().map_or(0, String::len)),
                        )
                    })
            });
        if fits {
            Ok(Self::search_output(
                query,
                observations,
                response,
                citations,
                pending,
            ))
        } else {
            let query = query.to_owned();
            bounded_cpu(slots, move || {
                Self::search_output(&query, observations, response, citations, pending)
            })
            .await
        }
    }

    fn search_output(
        query: &str,
        observations: bool,
        response: crate::recall::RecallResponse,
        include_facts: bool,
        pending: i64,
    ) -> ToolOutput {
        let mut output = ToolOutput::default();
        output.data.insert("query".into(), json!(query));
        output.data.insert(
            if observations {
                "observations"
            } else {
                "memories"
            }
            .into(),
            Value::Array(Vec::new()),
        );
        if !observations {
            let chunks = response.chunks.unwrap_or_default();
            let chunks = if chunks.is_empty() {
                JsonObject::new()
            } else {
                let mut dates = HashMap::new();
                for memory in &response.results {
                    if let Some(id) = memory.chunk_id.as_deref() {
                        dates.entry(id).or_insert(memory.mentioned_at);
                    }
                }
                chunks
                    .into_iter()
                    .map(|(id, chunk)| {
                        let mentioned = dates.get(id.as_str()).copied().flatten();
                        (
                            id,
                            Value::Object(JsonObject::from_iter([
                                ("chunk_text".into(), Value::String(chunk.text)),
                                ("mentioned_at".into(), json!(mentioned)),
                            ])),
                        )
                    })
                    .collect()
            };
            output.data.insert("chunks".into(), Value::Object(chunks));
        }
        output.primary = Some(PrimaryRows::Facts(PrimaryFacts {
            observations,
            citations: include_facts,
            facts: response.results,
        }));
        if observations {
            output.source_facts = Some(SourceFacts {
                citations: include_facts,
                facts: response.source_facts.unwrap_or_default(),
            });
            output
                .data
                .insert("source_facts".into(), Value::Object(JsonObject::new()));
            output.data.insert("is_stale".into(), json!(pending > 0));
            output.data.insert(
                "freshness".into(),
                json!(match pending {
                    0 => "up_to_date",
                    1..=9 => "slightly_stale",
                    _ => "stale",
                }),
            );
        }
        output
    }

    async fn search_pages(&self, query: &str, limit: i64, tokens: i64) -> Result<ToolOutput> {
        let embedding = self
            .queries
            .entry(query)
            .await
            .embedding(self.engine.embedder.as_ref(), query)
            .await?;
        let (_, mut items) = self
            .engine
            .store
            .fold_search_reflect_mental_models(
                self.schema,
                self.bank,
                &ReflectPageQuery {
                    query,
                    embedding: &embedding,
                    tags: &self.filter.tags,
                    exclude: self.request.excluded_pages(),
                    text_search: self.config.enable_text_search,
                    limit,
                },
                (size(tokens), Vec::new()),
                |(remaining, mut items), page, relevance| async move {
                    let (remaining, mut item) = self
                        .pack_page(page, remaining, items.is_empty(), true)
                        .await?;
                    if let Some(item) = item.as_mut() {
                        item.item["relevance"] = json!(relevance);
                    }
                    items.extend(item);
                    Ok((remaining, items))
                },
            )
            .await?;
        self.annotate_page_staleness(&mut items).await?;
        Ok(ToolOutput {
            data: JsonObject::from_iter([
                ("query".into(), json!(query)),
                ("mental_models".into(), json!([])),
            ]),
            primary: Some(PrimaryRows::Pages(items)),
            ..ToolOutput::default()
        })
    }

    async fn pack_page(
        &self,
        page: ReflectPage,
        remaining: usize,
        first: bool,
        snippet: bool,
    ) -> Result<(usize, Option<PageRow>)> {
        // A non-first full read with no budget can only be omitted.
        if remaining == 0 && !first && !snippet && !page.content.is_empty() {
            return Ok((remaining, None));
        }
        let options = PagePacking {
            encoding: self.config.tokenizer_encoding,
            citations: self.request.include.facts.is_some(),
        };
        hs_core::cpu::bounded_cpu_if_large(&self.engine.cpu_slots, page.content.len(), move || {
            options.pack(page, remaining, first, snippet)
        })
        .await
    }

    async fn read_pages(&self, requested: &[String], tokens: i64) -> Result<ToolOutput> {
        let (_, pending, mut items, mut omitted) = self
            .engine
            .store
            .fold_reflect_pages_demand(
                self.schema,
                self.bank,
                requested,
                &self.filter.tags,
                self.request.excluded_pages(),
                (size(tokens), requested.iter(), Vec::new(), Vec::new()),
                |(remaining, _, items, _)| *remaining > 0 || items.is_empty(),
                |(remaining, mut pending, mut items, mut omitted), row| async move {
                    let row_id = match &row {
                        ReflectPageRead::Full(page) => &page.id,
                        ReflectPageRead::Omitted(id) => id,
                    };
                    // Rows arrive in request order. IDs before this row were
                    // missing or outside scope; record them without a map.
                    for id in pending.by_ref() {
                        if id == row_id {
                            let (remaining, item) = match row {
                                ReflectPageRead::Full(page) => {
                                    self.pack_page(page, remaining, items.is_empty(), false)
                                        .await?
                                }
                                ReflectPageRead::Omitted(_) => (remaining, None),
                            };
                            if let Some(item) = item {
                                items.push(item);
                            } else {
                                omitted.push(id);
                            }
                            return Ok((remaining, pending, items, omitted));
                        }
                        omitted.push(id);
                    }
                    Err(anyhow::anyhow!("Unexpected mental-model read order").into())
                },
            )
            .await?;
        omitted.extend(pending);
        self.annotate_page_staleness(&mut items).await?;
        Ok(ToolOutput {
            data: JsonObject::from_iter([
                ("mental_models".into(), json!([])),
                ("not_read".into(), json!(omitted)),
            ]),
            primary: Some(PrimaryRows::Pages(items)),
            ..ToolOutput::default()
        })
    }

    async fn annotate_page_staleness(&self, items: &mut [PageRow]) -> Result<()> {
        let ids = items
            .iter()
            .filter_map(|row| row.item["id"].as_str())
            .collect::<Vec<_>>();
        let freshness = self
            .engine
            .store
            .reflect_page_staleness(self.schema, self.bank, &ids, &self.filter.tags)
            .await?;
        for row in items {
            // A page changed or removed after packing cannot be confirmed
            // fresh against the newer snapshot.
            let stale = row.item["id"]
                .as_str()
                .and_then(|id| freshness.get(id))
                .is_none_or(|(updated, stale)| *stale || row.item["updated_at"] != json!(updated));
            row.item["is_stale"] = json!(stale);
            row.item["staleness_reason"] =
                json!(stale.then_some("new or changed memories since last refresh"));
        }
        Ok(())
    }

    async fn expand(
        &self,
        requested: &[String],
        documents: bool,
        tokens: i64,
        terminal: bool,
    ) -> Result<ToolOutput> {
        let requested: Vec<_> = requested
            .iter()
            .map(|id| (id, canonical_uuid(id)))
            .collect();
        let uuids = requested
            .iter()
            .filter_map(|(_, uuid)| *uuid)
            .collect::<Vec<_>>();
        let encoding = self.config.tokenizer_encoding;
        let sources = self
            .engine
            .store
            .reflect_sources_bounded(
                self.schema,
                self.bank,
                &uuids,
                &self.filter.tags,
                documents,
                ReflectSourceBudget {
                    encoding,
                    tokens: size(tokens),
                    cpu_slots: Some(&self.engine.cpu_slots),
                },
            )
            .await?;
        let citations = self.request.include.facts.is_some();
        let mut remaining = CPU_WORK_BYTES - 1;
        let fits = requested
            .iter()
            .all(|(id, _)| charge(&mut remaining, id.len().saturating_add(64)))
            && sources.fits_projection(remaining);
        if fits {
            Self::expand_output(
                requested.into_iter().map(|(id, uuid)| (id.as_str(), uuid)),
                sources,
                citations,
                terminal,
            )
        } else {
            let requested: Vec<_> = requested
                .into_iter()
                .map(|(id, uuid)| (id.clone(), uuid))
                .collect();
            bounded_cpu(&self.engine.cpu_slots, move || {
                Self::expand_output(
                    requested.iter().map(|(id, uuid)| (id.as_str(), *uuid)),
                    sources,
                    citations,
                    terminal,
                )
            })
            .await?
        }
    }

    fn expand_output<'a>(
        requested: impl ExactSizeIterator<Item = (&'a str, Option<uuid::Uuid>)>,
        mut sources: ReflectExpansions,
        citations: bool,
        terminal: bool,
    ) -> Result<ToolOutput> {
        let mut results = Vec::with_capacity(requested.len());
        let mut visibility = terminal.then(Evidence::default);
        let mut memories = Vec::new();
        for (id, uuid) in requested {
            let Some(expansion) = uuid.map(|uuid| sources.remove(uuid)).transpose()?.flatten()
            else {
                results.push(json!({"memory_id":id,"error":"Memory not found"}));
                continue;
            };
            results.push(expansion_item(
                id,
                expansion,
                citations,
                visibility.as_mut(),
                &mut memories,
            ));
        }
        Ok(ToolOutput {
            data: JsonObject::from_iter([("results".into(), Value::Array(results))]),
            memories,
            terminal_uuids: visibility.map(|state| state.into_answer_state().1),
            ..ToolOutput::default()
        })
    }
}

fn expansion_item(
    id: &str,
    expansion: ReflectExpansion<'_>,
    citations: bool,
    mut visibility: Option<&mut Evidence>,
    memories: &mut Vec<ReflectFact>,
) -> Value {
    let unit = expansion.memory;
    let memory = crate::recall::RecallResult::from_fact(
        unit.id,
        unit.fact_type,
        unit.chunk_id,
        unit.tags,
        unit.fact,
    );
    let mut result = json!({"memory_id":id, "memory":null});
    if let Some(document_id) = memory.document_id.as_deref() {
        if unit.document_visible {
            if let Some(document) = expansion.document {
                if let Some(state) = visibility.as_deref_mut() {
                    state.see(document_id);
                    if let Some(text) = document.text {
                        state.see(text);
                    }
                    if let Some(params) = document.retain_params {
                        state.see_value(params);
                    }
                } else {
                    result["document"] = json!({"id":document_id,"full_text":document.text,
                        "metadata": document.retain_params.and_then(|params| params.get("metadata")),
                        "retain_params":document.retain_params});
                }
            }
            if let Some(chunk) = expansion.chunk {
                if let Some(state) = visibility.as_deref_mut() {
                    state.see(chunk.id);
                    state.see(chunk.text);
                    state.see(chunk.document_id);
                    result["chunk"] = json!({"id":chunk.id});
                } else {
                    result["chunk"] = json!({"id":chunk.id,"text":chunk.text,
                        "index":chunk.index,"document_id":chunk.document_id,"mentioned_at":memory.mentioned_at});
                }
            }
        } else if visibility.is_none() {
            result["source_withheld"] =
                json!("The source of this memory is outside the current tag scope.");
        }
    }
    result["memory"] = if let Some(state) = visibility {
        state.see_primary_fact(&memory);
        let item = json!({"id":memory.id,"type":memory.fact_type,"source_fact_ids":memory.source_fact_ids});
        if citations {
            memories.push(memory.into());
        }
        item
    } else if citations {
        let compact = compact_fact(&memory);
        memories.push(memory.into());
        compact
    } else {
        compact_fact_owned(memory)
    };
    result
}

impl<'a> Retrieval<'a> {
    pub(super) fn prepare(
        call: &'a Call,
        ceiling: i64,
        limits: Limits,
        include_chunks: bool,
    ) -> Result<Self> {
        Ok(match call.name {
            ToolName::Recall | ToolName::SearchObservations => {
                let observations = call.name == ToolName::SearchObservations;
                Self::Search {
                    query: query(call)?,
                    observations,
                    tokens: token_limit(
                        call,
                        "max_tokens",
                        if observations {
                            limits.observations
                        } else {
                            limits.recall
                        },
                        ceiling,
                    )?,
                    chunks: (!observations && include_chunks)
                        .then(|| token_limit(call, "max_chunk_tokens", limits.chunks, ceiling))
                        .transpose()?,
                }
            }
            ToolName::SearchMentalModels => Self::SearchPages {
                query: query(call)?,
                limit: integer(call, "max_results", 5)?.clamp(1, 100),
                tokens: limits.pages.min(ceiling),
            },
            ToolName::ReadMentalModels => Self::ReadPages {
                ids: required_ids(call, "mental_model_ids")?,
                tokens: token_limit(call, "max_tokens", limits.pages, ceiling)?,
            },
            ToolName::Expand => {
                let ids = required_ids(call, "memory_ids")?;
                let documents = match call
                    .arguments
                    .get("depth")
                    .and_then(Value::as_str)
                    .unwrap_or("chunk")
                {
                    "chunk" => false,
                    "document" => true,
                    _ => return Err(Error::Upstream("Invalid expand depth".into())),
                };
                Self::Expand {
                    ids,
                    documents,
                    tokens: ceiling,
                }
            }
            ToolName::Done => return Err(Error::Upstream("Unknown reflect tool".into())),
        })
    }
}

/// Owned row packing can run on the shared CPU worker without borrowing a row
/// stream or retaining a second copy of a page.
#[derive(Clone, Copy)]
struct PagePacking {
    encoding: hs_core::tokens::Encoding,
    citations: bool,
}

impl PagePacking {
    fn pack(
        self,
        page: ReflectPage,
        mut remaining: usize,
        first: bool,
        snippet: bool,
    ) -> (usize, Option<PageRow>) {
        let cost = self.encoding.count_at_most(&page.content, remaining);
        if !first && cost.is_none() && !snippet {
            return (remaining, None);
        }
        let mut item = json!({"id":page.id,"name":page.name,"tags":page.tags,"updated_at":page.last_refreshed_at});
        let mut evidence = None;
        if first || cost.is_some() {
            remaining = cost.map_or(0, |cost| remaining.saturating_sub(cost));
            if self.citations {
                item["content"] = Value::Null;
                evidence = Some(page_evidence(page));
            } else {
                item["content"] = Value::String(page.content);
            }
        } else {
            item["snippet"] = json!(crate::mental_models::page_snippet(&page.content));
            item["content_chars"] = json!(page.content.chars().count());
        }
        (
            remaining,
            Some(PageRow {
                item,
                citation: evidence,
            }),
        )
    }
}

fn page_evidence(page: ReflectPage) -> MentalModelEvidence {
    MentalModelEvidence {
        id: page.id,
        text: page.content,
        context: Some(page.name),
    }
}

fn query(call: &Call) -> Result<&str> {
    call.arguments
        .get("query")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| Error::Upstream(format!("{} requires a query", call.name)))
}

fn integer(call: &Call, name: &str, default: i64) -> Result<i64> {
    let Some(value) = call.arguments.get(name) else {
        return Ok(default);
    };
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
        .ok_or_else(|| Error::Upstream(format!("{} requires an integer {name}", call.name)))
}

fn token_limit(call: &Call, name: &str, default: i64, ceiling: i64) -> Result<i64> {
    let value = integer(call, name, default)?;
    // Configured defaults may be below the model's minimum request.
    Ok(if call.arguments.contains_key(name) {
        value.clamp(1000, ceiling.max(1000))
    } else {
        value.min(ceiling).max(1)
    })
}

fn required_ids(call: &Call, key: &str) -> Result<Vec<String>> {
    let mut seen = HashSet::new();
    let values: Vec<_> = ids(&call.arguments, key)
        .chain(call.arguments.get(key).and_then(Value::as_str))
        .filter(|id| seen.insert(*id))
        .take(100)
        .map(str::to_owned)
        .collect();
    if values.is_empty() {
        return Err(Error::Upstream(format!("{} requires {key}", call.name)));
    }
    Ok(values)
}

fn size(value: i64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bounded_search_projection_defers_sources_and_bounds_chunk_indexing() {
        use crate::recall::{RecallResponse, RecallResult};
        use hs_store::recall::RecallHydratedFact;
        let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let closed = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
        closed.close();
        let id = uuid::Uuid::from_u128(1);
        let fact = RecallResult::from_fact(
            id,
            FactType::World,
            None,
            Vec::new(),
            RecallHydratedFact {
                text: "compiler".repeat(CPU_WORK_BYTES / 2),
                context: None,
                document_id: None,
                occurred_start: None,
                occurred_end: None,
                mentioned_at: None,
                proof_count: None,
                metadata: JsonObject::new(),
            },
        );
        let response = RecallResponse {
            source_facts: Some([(id, fact)].into()),
            ..Default::default()
        };
        let mut expected = Tools::search_output("compiler", true, response.clone(), true, 0);
        let mut actual = Tools::search_output_bounded(&closed, "compiler", true, response, true, 0)
            .await
            .unwrap();
        assert_eq!(actual.data["source_facts"], json!({}));
        assert!(!actual.fits_payload(&mut (CPU_WORK_BYTES - 1)));
        actual.materialize_raw();
        expected.materialize_raw();
        assert_eq!(actual.data, expected.data);
        assert_eq!(
            serde_json::to_value(actual.memories).unwrap(),
            serde_json::to_value(expected.memories).unwrap()
        );
        let chunks = RecallResponse {
            chunks: Some(
                (0..5000)
                    .map(|index| {
                        let id = format!("chunk-{index}");
                        (
                            id.clone(),
                            crate::recall::ChunkData {
                                id,
                                text: "source".into(),
                                chunk_index: index,
                                truncated: false,
                                attachments: Vec::new(),
                            },
                        )
                    })
                    .collect(),
            ),
            ..Default::default()
        };
        assert!(matches!(
            Tools::search_output_bounded(&closed, "compiler", false, chunks.clone(), true, 0).await,
            Err(Error::Cancelled)
        ));
        let expected = Tools::search_output("compiler", false, chunks.clone(), true, 0);
        let actual = Tools::search_output_bounded(&slots, "compiler", false, chunks, true, 0)
            .await
            .unwrap();
        assert_eq!(actual.data, expected.data);
        assert!(
            Tools::search_output_bounded(
                &closed,
                "compiler",
                true,
                RecallResponse::default(),
                true,
                0
            )
            .await
            .is_ok()
        );
    }

    fn expansion_fixture(
        count: usize,
        text: &str,
        params: &Value,
        terminal: bool,
        citations: bool,
        sparse: bool,
    ) -> ToolOutput {
        use hs_store::{PackedChunk, PackedDocument, ReflectMemory, recall::RecallHydratedFact};
        use uuid::Uuid;
        let mut memories = Vec::new();
        let mut state = terminal.then(Evidence::default);
        let mut results = Vec::with_capacity(count);
        for n in 0..count {
            let id = Uuid::from_u128(n as u128 + 1);
            let value = ReflectExpansion {
                memory: ReflectMemory {
                    id,
                    fact_type: FactType::World,
                    tags: vec!["team".into()],
                    chunk_id: Some("source".into()),
                    document_visible: n % 4 != 2,
                    fact: RecallHydratedFact {
                        text: format!("fact {id}"),
                        context: Some(format!("context {}", Uuid::from_u128(2000))),
                        document_id: Some(Uuid::from_u128(3000).to_string()),
                        occurred_start: None,
                        occurred_end: None,
                        mentioned_at: None,
                        proof_count: None,
                        metadata: JsonObject::from_iter([(
                            "key".into(),
                            json!(Uuid::from_u128(4000)),
                        )]),
                    },
                },
                document: (!sparse || n % 4 != 3).then_some(PackedDocument {
                    text: (!sparse || n % 4 != 1).then_some(text),
                    retain_params: (!sparse || n % 4 != 1).then_some(params),
                }),
                chunk: Some(PackedChunk {
                    id: "source",
                    text,
                    document_id: "doc",
                    index: 0,
                }),
            };
            results.push(expansion_item(
                &id.to_string(),
                value,
                citations,
                state.as_mut(),
                &mut memories,
            ));
        }
        ToolOutput {
            data: JsonObject::from_iter([("results".into(), Value::Array(results))]),
            memories,
            terminal_uuids: state.map(|state| state.into_answer_state().1),
            ..ToolOutput::default()
        }
    }

    fn terminal_state(
        output: ToolOutput,
    ) -> (Value, (HashMap<String, String>, HashSet<uuid::Uuid>)) {
        let mut evidence = Evidence::default();
        evidence.present_owned(
            output,
            super::super::evidence::EvidenceMode {
                zone: None,
                scan_ids: true,
            },
            None,
        );
        let citations = serde_json::to_value(evidence.based_on(None, Vec::new())).unwrap();
        (citations, evidence.into_answer_state())
    }

    #[test]
    fn terminal_expansion_preserves_visible_ids_and_citations() {
        let text = format!("source {}", uuid::Uuid::from_u128(1000));
        let params = json!({"metadata":{uuid::Uuid::from_u128(6000).to_string(): uuid::Uuid::from_u128(5000)}});
        for (citations, sparse) in [(false, false), (true, false), (false, true), (true, true)] {
            let expected = terminal_state(expansion_fixture(
                4, &text, &params, false, citations, sparse,
            ));
            assert_eq!(
                expected,
                terminal_state(expansion_fixture(
                    4, &text, &params, true, citations, sparse
                ))
            );
            let mut typed = expansion_fixture(4, &text, &params, true, citations, sparse);
            let memories = std::mem::take(&mut typed.memories);
            let mut evidence = Evidence::default();
            let mut mode = super::super::evidence::EvidenceMode {
                zone: None,
                scan_ids: true,
            };
            evidence.present_shared(
                &typed,
                memories.into_iter().map(std::borrow::Cow::Owned),
                mode,
                None,
            );
            mode.scan_ids = false;
            evidence.present_owned(typed, mode, None);
            let based = serde_json::to_value(evidence.based_on(None, Vec::new())).unwrap();
            assert_eq!(expected, (based, evidence.into_answer_state()));
        }
    }

    #[test]
    #[ignore = "release-mode terminal expansion projection benchmark"]
    fn benchmark_terminal_expansion_projection() {
        use std::{hint::black_box, time::Instant};
        for (count, repeats) in [(4, 4), (32, 1000)] {
            let text =
                format!("Source evidence {}. 中華. ", uuid::Uuid::from_u128(1000)).repeat(repeats);
            let params = json!({"metadata":{"text":text,"id":uuid::Uuid::from_u128(5000)}});
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..7 {
                let mut states = Vec::new();
                for index in [trial % 2, 1 - trial % 2] {
                    let start = Instant::now();
                    let output = expansion_fixture(count, &text, &params, index == 1, true, false);
                    let state = black_box(terminal_state(output));
                    times[index].push(start.elapsed());
                    states.push(state);
                }
                assert_eq!(states[0], states[1]);
            }
            for time in &mut times {
                time.sort_unstable();
            }
            println!(
                "expansion n={count} source bytes={}: eager {:?}, terminal {:?}",
                text.len(),
                times[0][3],
                times[1][3]
            );
        }
    }

    #[test]
    fn search_options_normalize_once_in_request_order() {
        let request = ReflectRequest {
            fact_types: Some(vec![
                FactType::Experience,
                FactType::Observation,
                FactType::World,
                FactType::Experience,
            ]),
            reflect_search_observations_include_entities: Some(false),
            ..ReflectRequest::default()
        };
        assert_eq!(
            request.recall_fact_types(),
            [FactType::Experience, FactType::World]
        );
        for (configured, expected) in [(-1, None), (0, Some(-1)), (123, Some(123))] {
            let config = HindsightConfig {
                reflect_source_facts_max_tokens: configured,
                ..Default::default()
            };
            let limits = Limits::new(&request, &config).unwrap();
            assert_eq!(
                limits.source_facts.map(|source| source.max_tokens),
                expected
            );
            assert!(!limits.entities);
        }
    }

    #[test]
    fn effective_read_arguments_preserve_defaults_order_and_validation() {
        let config = HindsightConfig::default();
        let limits = Limits::new(&ReflectRequest::default(), &config).unwrap();
        let call = |name, args: Value| {
            let Value::Object(arguments) = args else {
                panic!("Expected fixture object");
            };
            Call { name, arguments }
        };
        let one = call(ToolName::ReadMentalModels, json!({"mental_model_ids":"p1"}));
        let equivalent = call(
            ToolName::ReadMentalModels,
            json!({"mental_model_ids":["p1","p1"],"max_tokens":"1000","reason":"read it"}),
        );
        assert_eq!(
            Retrieval::prepare(&one, 1000, limits, false).unwrap(),
            Retrieval::prepare(&equivalent, 1000, limits, false).unwrap()
        );
        let ordered = call(
            ToolName::ReadMentalModels,
            json!({"mental_model_ids":["p1","p2"]}),
        );
        let reversed = call(
            ToolName::ReadMentalModels,
            json!({"mental_model_ids":["p2","p1"]}),
        );
        assert_ne!(
            Retrieval::prepare(&ordered, 1000, limits, false).unwrap(),
            Retrieval::prepare(&reversed, 1000, limits, false).unwrap()
        );
        let invalid = call(
            ToolName::Expand,
            json!({"memory_ids":["f1"],"depth":"wrong"}),
        );
        assert!(
            Retrieval::prepare(&invalid, 1000, limits, false)
                .unwrap_err()
                .to_string()
                .contains("Invalid expand depth")
        );
        let missing = call(ToolName::ReadMentalModels, json!({"mental_model_ids":[]}));
        assert!(
            Retrieval::prepare(&missing, 1000, limits, false)
                .unwrap_err()
                .to_string()
                .contains("requires mental_model_ids")
        );
        let invalid_limit = call(
            ToolName::Recall,
            json!({"query":"compiler","max_tokens":"invalid"}),
        );
        assert!(
            Retrieval::prepare(&invalid_limit, 1000, limits, false)
                .unwrap_err()
                .to_string()
                .contains("requires an integer max_tokens")
        );
    }
}
