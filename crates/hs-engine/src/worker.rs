//! PostgreSQL-backed task execution and coordinated shutdown.
mod maintenance;
mod operations;
pub use operations::OperationView;
mod webhook;

use crate::{MemoryEngine, mental_models::QueuedMentalModelRefresh};
use hs_core::{
    ClaimStamp, Error, RequestContext, Result, WorkerClaim,
    config::HindsightConfig,
    types::{AsyncOperation, JsonObject},
};
use hs_models::llm::ProviderError;
use hs_store::{OperationOutcome, PgStore, Schema, missing_relation};
use jiff::Timestamp;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{Mutex, mpsc},
    task::JoinSet,
    time::{Instant, MissedTickBehavior},
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub use webhook::{HttpConfig as WebhookHttpConfig, validate_webhook_url};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum TaskKind {
    Consolidation,
    GraphMaintenance,
    MentalModelRefresh,
    Retain,
    VectorMaintenance,
    Webhook,
    FileRetain,
    DeleteDocuments,
    DocumentExport,
    DocumentImport,
    BankExport,
    BankImport,
    BankClone,
    SessionSync,
    KnowledgeIngest,
}
impl TaskKind {
    const ALL: [Self; 15] = [
        Self::Consolidation,
        Self::GraphMaintenance,
        Self::MentalModelRefresh,
        Self::Retain,
        Self::VectorMaintenance,
        Self::Webhook,
        Self::FileRetain,
        Self::DeleteDocuments,
        Self::DocumentExport,
        Self::DocumentImport,
        Self::BankExport,
        Self::BankImport,
        Self::BankClone,
        Self::SessionSync,
        Self::KnowledgeIngest,
    ];
    const fn index(self) -> usize {
        self as usize
    }
    fn wire_types(self) -> &'static [&'static str] {
        match self {
            Self::Consolidation => &["consolidation"],
            Self::GraphMaintenance => &["graph_maintenance"],
            Self::MentalModelRefresh => &["refresh_mental_model"],
            Self::Retain => &["retain", "batch_retain"],
            Self::VectorMaintenance => &["vector_index_maintenance"],
            Self::Webhook => &["webhook_delivery"],
            Self::FileRetain => &["file_convert_retain"],
            Self::DeleteDocuments => &["delete_documents"],
            Self::DocumentExport => &["export_documents"],
            Self::DocumentImport => &["import_documents"],
            Self::BankExport => &["export_bank"],
            Self::BankImport => &["import_bank"],
            Self::BankClone => &["clone_bank"],
            Self::SessionSync => &["session_sync"],
            Self::KnowledgeIngest => &["knowledge_ingest"],
        }
    }
    fn parse(wire: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.wire_types().contains(&wire))
    }
    fn timeout(self, config: &HindsightConfig) -> Option<Duration> {
        let seconds = match self {
            Self::Retain | Self::FileRetain | Self::SessionSync => config.retain_wall_timeout,
            Self::Consolidation => config.consolidation_wall_timeout,
            Self::MentalModelRefresh => config.reflect_wall_timeout,
            Self::Webhook => 600,
            Self::VectorMaintenance
            | Self::GraphMaintenance
            | Self::DeleteDocuments
            | Self::DocumentExport
            | Self::DocumentImport
            | Self::BankExport
            | Self::BankImport
            | Self::BankClone
            | Self::KnowledgeIngest => 7200,
        };
        u64::try_from(seconds)
            .ok()
            .filter(|v| *v > 0)
            .map(Duration::from_secs)
    }
}
const WAKE_CAPACITY: usize = 128;
const DEBOUNCE: Duration = Duration::from_millis(50);
const CLAIM_CHECK: Duration = Duration::from_millis(500);
const MAX_ERROR_CHARS: usize = 5000;

/// One worker can serve all migrated tenants, or an explicit subset.
pub struct Worker {
    engine: Arc<MemoryEngine>,
    id: String,
    slots: SlotLimits,
    poll: Duration,
    drain: Duration,
    retries: i64,
    schemas: Option<Arc<[String]>>,
    status: Arc<WorkerStatus>,
    webhook: Arc<webhook::Sender>,
    types: Vec<&'static str>,
}

/// Snapshot of worker readiness and occupied slots for the service endpoints.
pub struct WorkerStatus {
    ready: AtomicBool,
    active: AtomicUsize,
    capacity: usize,
}
impl WorkerStatus {
    #[must_use]
    pub fn ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn active(&self) -> usize {
        self.active.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

type SlotCounts = [usize; TaskKind::ALL.len()];

struct SlotLimits {
    total: usize,
    reservations: SlotCounts,
}
#[derive(Default)]
struct Availability {
    reserved: SlotCounts,
    shared: usize,
    total: usize,
}
impl Availability {
    fn probe_types<'a>(&self, all: &'a [&'static str]) -> std::borrow::Cow<'a, [&'static str]> {
        if self.shared > 0 {
            return std::borrow::Cow::Borrowed(all);
        }
        std::borrow::Cow::Owned(
            TaskKind::ALL
                .into_iter()
                .filter(|kind| self.reserved[kind.index()] > 0)
                .flat_map(TaskKind::wire_types)
                .copied()
                .collect(),
        )
    }
}
impl SlotLimits {
    fn available(&self, counts: &SlotCounts) -> Availability {
        let active = counts.iter().sum::<usize>();
        let mut in_reserved = 0;
        let reserved = std::array::from_fn(|index| {
            let used = counts[index];
            let limit = self.reservations[index];
            in_reserved += used.min(limit);
            limit.saturating_sub(used)
        });
        let shared = self
            .total
            .saturating_sub(self.reservations.iter().sum())
            .saturating_sub(active.saturating_sub(in_reserved));
        Availability {
            reserved,
            shared,
            total: self.total.saturating_sub(active),
        }
    }
}

struct Transition {
    outcome: OperationOutcome,
    metadata: JsonObject,
}
impl Transition {
    fn new(outcome: OperationOutcome) -> Self {
        Self {
            outcome,
            metadata: JsonObject::new(),
        }
    }
    fn completed<T: Serialize>(result: &T) -> Result<Self> {
        let value = serde_json::to_value(result).map_err(anyhow::Error::from)?;
        let Value::Object(object) = value else {
            return Err(anyhow::anyhow!("Task result is not an object").into());
        };
        Ok(Self::new(OperationOutcome::Completed(object)))
    }
}

impl Worker {
    /// Create a worker using the engine's server settings.
    /// # Errors
    /// Returns invalid worker limits or durations.
    pub fn new(engine: Arc<MemoryEngine>) -> Result<Self> {
        let config = &engine.config;
        let total = usize::try_from(config.worker_max_slots)
            .ok()
            .filter(|n| (1..=1000).contains(n))
            .ok_or_else(|| {
                Error::BadRequest("WORKER_MAX_SLOTS must be between 1 and 1000".into())
            })?;
        let mut reservations: SlotCounts = Default::default();
        for (kind, limit) in &config.worker_slot_reservations {
            let limit = usize::try_from(*limit)
                .map_err(|_| Error::BadRequest("Negative worker slot reservation".into()))?;
            if let Some(kind) = TaskKind::parse(kind)
                && limit > 0
            {
                // Both retain spellings share one reservation.
                let entry = &mut reservations[kind.index()];
                *entry = (*entry).max(limit.min(total));
            }
        }
        let poll = Duration::from_millis(
            u64::try_from(config.worker_poll_interval_ms)
                .ok()
                .filter(|v| *v > 0)
                .ok_or_else(|| {
                    Error::BadRequest("WORKER_POLL_INTERVAL_MS must be positive".into())
                })?,
        );
        let drain = Duration::try_from_secs_f64(config.worker_shutdown_drain_seconds)
            .map_err(|_| Error::BadRequest("Invalid worker drain timeout".into()))?;
        let id = config
            .worker_id
            .clone()
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| {
                format!(
                    "hs-rs:{}",
                    std::env::var("HOSTNAME")
                        .or_else(|_| std::env::var("HOST"))
                        .unwrap_or_else(|_| Uuid::new_v4().to_string())
                )
            });
        Ok(Self {
            slots: SlotLimits {
                total,
                reservations,
            },
            poll,
            drain,
            retries: config.worker_max_retries.max(0),
            id,
            schemas: None,
            status: Arc::new(WorkerStatus {
                ready: AtomicBool::new(false),
                active: AtomicUsize::new(0),
                capacity: total,
            }),
            webhook: Arc::new(webhook::Sender::new(&config.webhook_allowed_hosts)),
            types: TaskKind::ALL
                .into_iter()
                .flat_map(TaskKind::wire_types)
                .copied()
                .collect(),
            engine,
        })
    }

    /// Restrict this worker and its maintenance sweeps to the supplied tenants.
    /// # Errors
    /// Rejects invalid schema names.
    pub fn with_schemas(mut self, mut schemas: Vec<String>) -> Result<Self> {
        for schema in &schemas {
            Schema::new(schema)?;
        }
        schemas.sort_unstable();
        schemas.dedup();
        self.schemas = Some(schemas.into());
        Ok(self)
    }

    /// The stable identity used in claimed operation rows.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Shared status for the worker's health and metrics endpoints.
    #[must_use]
    pub fn status(&self) -> Arc<WorkerStatus> {
        self.status.clone()
    }

    async fn schemas(&self) -> Result<Arc<[String]>> {
        match &self.schemas {
            Some(schemas) => Ok(schemas.clone()),
            None => self.engine.worker_schemas().await.map(Into::into),
        }
    }

    /// Run until cancellation, recovering prior owned claims and draining on shutdown.
    /// # Errors
    /// Propagates unrecoverable ownership, execution bookkeeping or storage failures.
    #[allow(clippy::too_many_lines)] // Keep claim, drain and lease release in one lifecycle.
    pub async fn run(&self, shutdown: CancellationToken) -> Result<()> {
        let store = &self.engine.store;
        let mut lease = store
            .try_worker_identity_lease(&self.id)
            .await?
            .ok_or_else(|| Error::Conflict("A worker already owns this worker ID".into()))?;
        let mut schemas = self.schemas().await?;
        for name in schemas.iter() {
            let schema = Schema::new(name)?;
            match store
                .reclaim_worker_claims(&schema, &self.id, Some(self.retries), None)
                .await
            {
                Ok(0) => {}
                Ok(reclaimed) => {
                    tracing::info!(
                        schema = schema.as_str(),
                        reclaimed,
                        "Recovered interrupted operations"
                    );
                }
                Err(error) if missing_relation(&error) => {}
                Err(error) => return Err(error),
            }
        }
        self.status.ready.store(true, Ordering::Relaxed);
        tracing::info!(worker = %self.id, schemas = schemas.len(), "Worker started");
        let background_stop = CancellationToken::new();
        let (wake_tx, mut wake_rx) = mpsc::channel(WAKE_CAPACITY);
        let listener = tokio::spawn(listen(store.clone(), wake_tx, background_stop.clone()));
        let maintenance = tokio::spawn(maintenance::run(
            self.engine.clone(),
            self.schemas.clone(),
            background_stop.clone(),
        ));
        let task_cancel = CancellationToken::new();
        let mut state = Active::default();
        let monitor_stop = CancellationToken::new();
        let mut monitor = tokio::spawn(monitor_claims(
            store.clone(),
            self.id.clone(),
            state.claims.clone(),
            monitor_stop.clone(),
        ));
        let mut monitor_finished = false;
        let mut tick = tokio::time::interval_at(Instant::now() + self.poll, self.poll);
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let mut notifications = HashMap::<String, Instant>::new();
        let mut scan = Some(None);
        let result = loop {
            if shutdown.is_cancelled() {
                break Ok(());
            }
            if let Some(target) = scan.take() {
                if let Err(error) = lease.check().await {
                    break Err(error);
                }
                if let Err(error) = self
                    .claim(
                        &mut state,
                        &schemas,
                        target.as_deref(),
                        &task_cancel,
                        &shutdown,
                    )
                    .await
                {
                    // Releasing claims is safer than continuing if fetching or spawning a claimed batch failed.
                    break Err(error);
                }
            }
            self.status
                .active
                .store(state.tasks.len(), Ordering::Relaxed);
            tokio::select! {
                biased;
                ()=shutdown.cancelled()=>break Ok(()),
                result=state.tasks.join_next(),if !state.tasks.is_empty()=>{
                    if let Err(error)=state.joined(result).await {break Err(error)}
                    if let Err(error) = state.drain_ready().await { break Err(error); }
                    scan=Some(None);
                }
                result=&mut monitor=>{
                    monitor_finished=true;
                    task_cancel.cancel();
                    break monitor_result(result);
                }
                _=tick.tick()=>{
                    notifications.retain(|_,seen|seen.elapsed()<self.poll);
                    match self.schemas().await { Ok(names)=>schemas=names,Err(error)=>break Err(error) }
                    scan=Some(None);
                }
                notice=wake_rx.recv()=>{
                    let Some(first) = notice else {
                        break Err(anyhow::anyhow!("Worker notification task stopped").into());
                    };
                    // Drain at most the bounded channel capacity before another
                    // lease check. Reconnect notices still require a full scan.
                    let notices = std::iter::once(first).chain(
                        std::iter::from_fn(|| wake_rx.try_recv().ok()).take(WAKE_CAPACITY - 1)
                    ).collect::<Vec<_>>();
                    let reconnect = notices.iter().any(Option::is_none);
                    if reconnect || self.schemas.is_none() && notices.iter().flatten().any(|name| !schemas.contains(name) && self.engine.may_discover_schema(name)) {
                        match self.schemas().await { Ok(names)=>schemas=names,Err(error)=>break Err(error) }
                    }
                    if reconnect {
                        scan=Some(None);
                    } else if let Some(targets) = notification_targets(notices.into_iter(), &schemas, &mut notifications)
                        && !targets.is_empty()
                    {
                        scan=Some(Some(targets));
                    }
                }

            }
        };
        background_stop.cancel();
        self.status.ready.store(false, Ordering::Relaxed);
        match &result {
            Ok(()) => {
                tracing::info!(worker = %self.id, active = state.tasks.len(), "Worker stopping");
            }
            Err(error) => {
                tracing::error!(worker = %self.id, active = state.tasks.len(), %error, "Worker stopping after an error");
            }
        }
        let mut drain_error = None;
        let drain = tokio::time::timeout(self.drain, async {
            while !state.tasks.is_empty() {
                tokio::select! {
                    joined=state.tasks.join_next()=>{
                        if let Err(error) = state.joined(joined).await { drain_error.get_or_insert(error); }
                    }
                    result=&mut monitor,if !monitor_finished=>{
                        monitor_finished=true;
                        task_cancel.cancel();
                        if let Err(error)=monitor_result(result) { drain_error.get_or_insert(error); }
                    }
                }
            }
        })
        .await;
        if drain.is_err() {
            tracing::warn!(
                unfinished = state.tasks.len(),
                "Worker drain timed out; releasing unfinished operations"
            );
            task_cancel.cancel();
            state.tasks.shutdown().await;
        }
        monitor_stop.cancel();
        if !monitor_finished {
            match tokio::time::timeout(Duration::from_secs(5), &mut monitor).await {
                Ok(Ok(Ok(()))) => {}
                Ok(result) => {
                    if let Err(error) = monitor_result(result) {
                        drain_error.get_or_insert(error);
                    }
                }
                Err(_) => {
                    monitor.abort();
                    let _ = monitor.await;
                }
            }
        }
        let mut release_error = None;
        for schema in &state.claimed {
            let schema = Schema::new(schema)?;
            if let Err(error) = store
                .reclaim_worker_claims(
                    &schema,
                    &self.id,
                    result.is_err().then_some(self.retries),
                    None,
                )
                .await
                && !missing_relation(&error)
            {
                release_error.get_or_insert(error);
            }
        }
        // Each background task observes its cancellation token. Give bounded time for any
        // current database request to finish, then stop it before returning.
        stop_background(listener).await;
        stop_background(maintenance).await;
        self.status.active.store(0, Ordering::Relaxed);
        drop(lease);
        result?;
        if let Some(error) = drain_error.or(release_error) {
            return Err(error);
        }
        Ok(())
    }

    async fn claim(
        &self,
        state: &mut Active,
        known_schemas: &[String],
        target: Option<&[String]>,
        cancel: &CancellationToken,
        shutdown: &CancellationToken,
    ) -> Result<()> {
        let mut slots = self.slots.available(&state.counts);
        if slots.total == 0 || slots.shared == 0 && slots.reserved.iter().all(|count| *count == 0) {
            return Ok(());
        }
        let schemas = target.unwrap_or(known_schemas);
        if schemas.is_empty() {
            return Ok(());
        }
        let start = if target.is_none() {
            let start = state.offset % schemas.len();
            state.offset = (start + 1) % schemas.len();
            start
        } else {
            0
        };
        let ordered: Vec<_> = schemas[start..]
            .iter()
            .chain(&schemas[..start])
            .map(String::as_str)
            .collect();
        let mut ready = Vec::with_capacity(ordered.len());
        for chunk in ordered.chunks(32) {
            if slots.total == 0 || shutdown.is_cancelled() {
                return Ok(());
            }
            let eligible = slots.probe_types(&self.types);
            if eligible.is_empty() {
                return Ok(());
            }
            let hints = slots
                .reserved
                .iter()
                .filter(|&&count| count > 0)
                .nth(1)
                .is_some();
            let available = self
                .engine
                .store
                .ready_operation_types(chunk, &eligible, hints)
                .await?;
            let mut available: HashMap<_, _> = available.into_iter().collect();
            // Preserve the worker's rotated order in both passes regardless of
            // PostgreSQL branch order. SKIP LOCKED still governs every claim.
            for &name in chunk {
                let Some(types) = available.remove(name) else {
                    continue;
                };
                if slots.total == 0 || shutdown.is_cancelled() {
                    return Ok(());
                }
                let tenant = Schema::new(name)?;
                let kinds = types.map(|types| {
                    let mut selected = [false; TaskKind::ALL.len()];
                    for wire in types {
                        if let Some(kind) = TaskKind::parse(&wire) {
                            selected[kind.index()] = true;
                        }
                    }
                    selected
                });
                self.claim_schema(state, &tenant, &mut slots, kinds.as_ref(), true, cancel)
                    .await?;
                ready.push((name, kinds));
            }
        }
        for (name, kinds) in ready {
            if slots.total == 0 || shutdown.is_cancelled() {
                return Ok(());
            }
            self.claim_schema(
                state,
                &Schema::new(name)?,
                &mut slots,
                kinds.as_ref(),
                false,
                cancel,
            )
            .await?;
        }
        Ok(())
    }

    async fn claim_schema(
        &self,
        state: &mut Active,
        schema: &Schema<'_>,
        slots: &mut Availability,
        kinds: Option<&[bool; TaskKind::ALL.len()]>,
        fair: bool,
        cancel: &CancellationToken,
    ) -> Result<()> {
        for kind in TaskKind::ALL {
            if kinds.is_some_and(|set| !set[kind.index()]) {
                continue;
            }
            let remaining = &mut slots.reserved[kind.index()];
            let limit = (*remaining)
                .min(slots.total)
                .min(if fair { 1 } else { usize::MAX });
            if limit == 0 {
                continue;
            }
            let count = self
                .claim_pool(state, schema, kind.wire_types(), limit, cancel)
                .await?;
            *remaining -= count;
            slots.total -= count;
        }
        let limit = slots
            .shared
            .min(slots.total)
            .min(if fair { 1 } else { usize::MAX });
        if limit > 0 {
            let count = self
                .claim_pool(state, schema, &self.types, limit, cancel)
                .await?;
            slots.shared -= count;
            slots.total -= count;
        }
        Ok(())
    }

    async fn claim_pool(
        &self,
        state: &mut Active,
        schema: &Schema<'_>,
        types: &[&str],
        limit: usize,
        cancel: &CancellationToken,
    ) -> Result<usize> {
        let rows = match self
            .engine
            .store
            .claim_batch_prioritized(
                schema,
                &self.id,
                types,
                i64::try_from(limit).map_err(anyhow::Error::from)?,
                &self.engine.config.worker_consolidation_bank_priority,
            )
            .await
        {
            Ok(rows) => rows,
            Err(error) if missing_relation(&error) => return Ok(0),
            Err(error) => {
                // The update may have committed before decoding or transport failed.
                state.claimed.insert(schema.as_str().to_owned());
                return Err(error);
            }
        };
        let count = rows.len();
        if count == 0 {
            return Ok(0);
        }
        state.claimed.insert(schema.as_str().to_owned());
        let mut claims = state.claims.lock().await;
        for row in rows {
            let kind = TaskKind::parse(&row.operation_type)
                .ok_or_else(|| Error::BadRequest("Unsupported worker operation type".into()))?;
            let claim = WorkerClaim::from_operation(&row)
                .ok_or_else(|| anyhow::anyhow!("Claim returned without ownership"))?;
            let stamp = claim.stamp();
            state.counts[kind.index()] += 1;
            let engine = self.engine.clone();
            let sender = self.webhook.clone();
            let schema = schema.as_str().to_owned();
            let cancel = cancel.child_token();
            claims
                .entry(schema.clone())
                .or_default()
                .insert(stamp, cancel.clone());
            state.tasks.spawn(async move {
                let result = Box::pin(execute_claim(
                    &engine, &sender, kind, &schema, &row, claim, cancel,
                ))
                .await;
                (kind, schema, stamp, result)
            });
        }
        Ok(count)
    }
}

fn notification_targets(
    notices: impl Iterator<Item = Option<String>>,
    schemas: &[String],
    notifications: &mut HashMap<String, Instant>,
) -> Option<Vec<String>> {
    let mut targets = Vec::new();
    for notice in notices {
        let name = notice?;
        if !schemas.contains(&name) {
            continue;
        }
        if notifications
            .get(&name)
            .is_none_or(|last| last.elapsed() >= DEBOUNCE)
        {
            notifications.insert(name.clone(), Instant::now());
            targets.push(name);
        }
    }
    Some(targets)
}

type ClaimRegistry = Arc<Mutex<HashMap<String, HashMap<ClaimStamp, CancellationToken>>>>;
type FinishedTask = (TaskKind, String, ClaimStamp, Result<()>);

#[derive(Default)]
struct Active {
    tasks: JoinSet<FinishedTask>,
    counts: SlotCounts,
    claims: ClaimRegistry,
    claimed: HashSet<String>,
    offset: usize,
}
impl Active {
    async fn joined(
        &mut self,
        result: Option<std::result::Result<FinishedTask, tokio::task::JoinError>>,
    ) -> Result<()> {
        let Some(result) = result else { return Ok(()) };
        let (kind, schema, stamp, result) = result.map_err(anyhow::Error::from)?;
        self.counts[kind.index()] = self.counts[kind.index()].saturating_sub(1);
        let mut claims = self.claims.lock().await;
        if let Some(active) = claims.get_mut(&schema) {
            active.remove(&stamp);
            if active.is_empty() {
                claims.remove(&schema);
            }
        }
        result
    }

    async fn drain_ready(&mut self) -> Result<()> {
        while let Some(result) = self.tasks.try_join_next() {
            self.joined(Some(result)).await?;
        }
        Ok(())
    }
}

fn monitor_result(result: std::result::Result<Result<()>, tokio::task::JoinError>) -> Result<()> {
    result
        .map_err(anyhow::Error::from)?
        .and_then(|()| Err(anyhow::anyhow!("Worker claim monitor stopped").into()))
}

async fn monitor_claims(
    store: Arc<PgStore>,
    worker: String,
    claims: ClaimRegistry,
    stop: CancellationToken,
) -> Result<()> {
    let mut tick = tokio::time::interval_at(Instant::now() + CLAIM_CHECK, CLAIM_CHECK);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            ()=stop.cancelled()=>return Ok(()),
            _=tick.tick()=>{}
        }
        // Never keep the registry locked during database I/O.
        let snapshot: Vec<_> = claims
            .lock()
            .await
            .iter()
            .map(|(name, active)| (name.clone(), active.keys().copied().collect::<Vec<_>>()))
            .collect();
        for (name, expected) in snapshot {
            let schema = Schema::new(&name)?;
            let invalid = tokio::select! {
                ()=stop.cancelled()=>return Ok(()),
                result=store.invalid_claims(&schema,&worker,&expected)=>match result {
                    Ok(invalid)=>invalid,
                    Err(error) if missing_relation(&error)=>expected,
                    Err(error)=>return Err(error),
                }
            };
            if !invalid.is_empty()
                && let Some(active) = claims.lock().await.get(&name)
            {
                for stamp in invalid {
                    if let Some(cancel) = active.get(&stamp) {
                        cancel.cancel();
                    }
                }
            }
        }
    }
}
async fn stop_background(mut task: tokio::task::JoinHandle<()>) {
    if tokio::time::timeout(Duration::from_secs(5), &mut task)
        .await
        .is_err()
    {
        task.abort();
        let _ = task.await;
    }
}
async fn listen(store: Arc<PgStore>, wake: mpsc::Sender<Option<String>>, stop: CancellationToken) {
    loop {
        let result =
            tokio::select! {()=stop.cancelled()=>return,result=store.listen_work()=>result};
        match result {
            Ok(mut listener) => {
                let _ = wake.try_send(None);
                loop {
                    tokio::select! {()=stop.cancelled()=>return,result=listener.recv()=>match result {Ok(schema)=>{if wake.try_send(schema).is_err()&&wake.is_closed(){return}},Err(error)=>{tracing::warn!(%error,"Worker notification listener reconnecting");break}}}
                }
            }
            Err(error) => {
                tracing::warn!(%error, "Worker notification listener could not connect; retrying");
            }
        }
        tokio::select! {()=stop.cancelled()=>return,()=tokio::time::sleep(Duration::from_secs(1))=>{}}
    }
}

#[allow(clippy::too_many_lines)] // Claim, telemetry, audit and the durable terminal transition share one outcome.
async fn execute_claim(
    engine: &MemoryEngine,
    sender: &webhook::Sender,
    kind: TaskKind,
    name: &str,
    op: &AsyncOperation,
    claim: WorkerClaim,
    cancel: CancellationToken,
) -> Result<()> {
    let started = Instant::now();
    let schema = Schema::new(name)?;
    match engine
        .store
        .worker_claim_is_live(&schema, &op.bank_id, &claim)
        .await
    {
        Ok(true) => {}
        Ok(false) => return Ok(()),
        Err(error) if missing_relation(&error) => return Ok(()),
        Err(error) => return Err(error),
    }
    let mut ctx = RequestContext {
        operation_id: Some(op.operation_id),
        worker_claim: Some(claim.clone()),
        retry_count: u32::try_from(op.retry_count).unwrap_or_default(),
        cancel: cancel.child_token(),
        ..RequestContext::internal(name)
    };
    let mut authorization = Ok(());
    if !matches!(
        kind,
        TaskKind::MentalModelRefresh | TaskKind::Retain | TaskKind::FileRetain
    ) {
        authorization = hs_core::QueuedAuthorization::restore(op.task_payload.as_ref(), &mut ctx);
    }
    let action = if kind == TaskKind::Retain {
        "batch_retain"
    } else {
        op.operation_type.as_str()
    };
    let mut audit = engine
        .begin_audit(&schema, &op.bank_id, action, "system", &ctx)
        .await;
    if let Some(event) = &mut audit
        && let Some(payload) = op.task_payload.as_ref()
    {
        event.request(payload);
    }
    let trace_operation = if matches!(kind, TaskKind::Retain | TaskKind::FileRetain) {
        "retain"
    } else {
        kind.wire_types().first().copied().unwrap_or("unknown")
    };
    let trace = engine.operation_trace(&op.bank_id, trace_operation, &ctx);
    let execution = Box::pin(trace.scope(Box::pin(async {
        authorization?;
        let payload = op.task_payload.as_ref();
        let bytes = match kind {
            TaskKind::FileRetain => payload
                .and_then(|value| value.get("source_byte_size"))
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(crate::files::file_upload_limits(&engine.config)?.1),
            TaskKind::KnowledgeIngest => {
                let source = payload
                    .and_then(|value| value.get("sources"))
                    .and_then(serde_json::Value::as_array)
                    .and_then(|sources| {
                        sources
                            .iter()
                            .filter_map(|source| {
                                source["size_bytes"]
                                    .as_u64()
                                    .and_then(|value| usize::try_from(value).ok())
                            })
                            .max()
                    })
                    .unwrap_or_else(|| {
                        usize::try_from(engine.config.kb_max_file_mb)
                            .unwrap_or_default()
                            .saturating_mul(1024 * 1024)
                    });
                crate::knowledge::ingest_buffers(&engine.config, source)
            }
            TaskKind::DocumentExport
            | TaskKind::DocumentImport
            | TaskKind::BankExport
            | TaskKind::BankImport
            | TaskKind::BankClone => crate::transfer::TRANSFER_BUFFER_BYTES,
            _ => 0,
        };
        engine.check_job_buffers(bytes)?;
        let _buffers = engine.reserve_buffers(bytes, None, &ctx).await?;
        Box::pin(dispatch(engine, sender, kind, &schema, op, &ctx)).await
    })));
    let timeout = kind.timeout(&engine.config);
    let execution = async {
        match timeout {
            Some(limit) => tokio::time::timeout(limit, execution).await.map_err(|_| {
                Error::Upstream(format!("{} wall-clock timeout", op.operation_type))
            })?,
            None => execution.await,
        }
    };
    tokio::pin!(execution);
    let result = tokio::select! {
        biased;
        ()=cancel.cancelled()=>{
            ctx.cancel.cancel();
            tracing::info!(operation_id=%op.operation_id,operation=%op.operation_type,bank=%op.bank_id,"Operation stopped before it finished");
            return Ok(())
        },
        result=&mut execution=>result,
    };
    ctx.cancel.cancel();
    let mut cause = None;
    let transition = match result {
        Ok(transition) => transition,
        Err(error) => {
            cause = Some(error.to_string());
            failure(&engine.config, op, &error)?
        }
    };
    log_unfinished(op, &transition.outcome, cause.as_deref(), started.elapsed());
    let completion = matches!(transition.outcome, OperationOutcome::Completed(_));
    let audit_status = match &transition.outcome {
        OperationOutcome::Completed(_) => "ok",
        OperationOutcome::Retry { .. } => "deferred",
        OperationOutcome::Failed(_) => "error",
        OperationOutcome::Cancelled(_) => "cancelled",
    };
    let result = apply_transition(engine, &schema, op, &claim, transition).await;
    // Retain or a file task can complete in its own bank transaction. For that
    // case, confirm the row instead of reporting success for a stale worker claim.
    let complete = completion
        && result.is_ok()
        && (result.as_ref().is_ok_and(|committed| *committed)
            || engine
                .store
                .get_operation_view(&schema, &op.bank_id, op.operation_id, false)
                .await
                .is_ok_and(|row| {
                    row.is_some_and(|row| row.status == hs_core::types::OperationStatus::Completed)
                }));
    if complete {
        tracing::info!(operation_id=%op.operation_id,operation=%op.operation_type,bank=%op.bank_id,elapsed=?started.elapsed(),"Operation completed");
    } else if let Err(error) = &result {
        tracing::error!(operation_id=%op.operation_id,operation=%op.operation_type,bank=%op.bank_id,%error,"Could not record the operation outcome");
    } else if completion {
        tracing::warn!(operation_id=%op.operation_id,operation=%op.operation_type,bank=%op.bank_id,"Operation finished but its completion was not accepted");
    }
    if complete || (audit_status != "deferred" && result.as_ref().is_ok_and(|committed| *committed))
    {
        let outcome = match audit_status {
            "ok" => "true",
            "cancelled" => "cancelled",
            _ => "false",
        };
        engine.store.telemetry().worker_operation_result(
            &op.bank_id,
            trace_operation,
            &ctx,
            outcome,
            started.elapsed().as_secs_f64(),
        );
    }
    if let Some(mut event) = audit {
        if complete {
            event.response(&json!({"status":"completed","operation_id":op.operation_id}));
        }
        let status = if result.is_err() || (completion && !complete) {
            "error"
        } else {
            audit_status
        };
        event.finish(status);
    }
    result.map(|_| ())
}

/// Report an operation that did not complete. The reason is also stored on its row,
/// but operators watch the log.
fn log_unfinished(
    op: &AsyncOperation,
    outcome: &OperationOutcome,
    cause: Option<&str>,
    elapsed: Duration,
) {
    let (id, operation, bank) = (&op.operation_id, &op.operation_type, &op.bank_id);
    match outcome {
        OperationOutcome::Completed(_) => {}
        OperationOutcome::Failed(error) => {
            tracing::error!(operation_id=%id,%operation,%bank,retries=op.retry_count,?elapsed,error,"Operation failed");
        }
        OperationOutcome::Cancelled(_) => {
            tracing::info!(operation_id=%id,%operation,%bank,?elapsed,"Operation cancelled");
        }
        OperationOutcome::Retry {
            at,
            message: Some(error),
            ..
        } => {
            tracing::warn!(operation_id=%id,%operation,%bank,retries=op.retry_count,?elapsed,retry_at=%at,error,"Operation will retry");
        }
        OperationOutcome::Retry { at, .. } => {
            tracing::info!(operation_id=%id,%operation,%bank,retry_at=%at,cause,"Operation deferred");
        }
    }
}

async fn apply_transition(
    engine: &MemoryEngine,
    schema: &Schema<'_>,
    op: &AsyncOperation,
    claim: &WorkerClaim,
    transition: Transition,
) -> Result<bool> {
    let completion = matches!(transition.outcome, OperationOutcome::Completed(_));
    match engine
        .store
        .finish_owned_claim(
            schema,
            &op.bank_id,
            claim,
            transition.outcome,
            transition.metadata,
        )
        .await
    {
        Ok(false)
            if completion
                && engine
                    .store
                    .worker_claim_is_live(schema, &op.bank_id, claim)
                    .await? =>
        {
            let retry = failure(
                &engine.config,
                op,
                &Error::Upstream(
                    "Completion rejected while a retain ANN checkpoint remains pending".into(),
                ),
            )?;
            if engine
                .store
                .finish_owned_claim(schema, &op.bank_id, claim, retry.outcome, retry.metadata)
                .await?
                || !engine
                    .store
                    .worker_claim_is_live(schema, &op.bank_id, claim)
                    .await?
            {
                Ok(false)
            } else {
                Err(anyhow::anyhow!("Could not transition live operation").into())
            }
        }
        Ok(transitioned) => Ok(transitioned),
        Err(error) if missing_relation(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

async fn dispatch(
    engine: &MemoryEngine,
    sender: &webhook::Sender,
    kind: TaskKind,
    schema: &Schema<'_>,
    op: &AsyncOperation,
    ctx: &RequestContext,
) -> Result<Transition> {
    let bank = &op.bank_id;
    match kind {
        TaskKind::Retain => {
            let result = engine.run_queued_retain(bank, op, ctx).await?;
            let mut transition = Transition::completed(&result)?;
            transition.metadata.insert(
                "unit_ids_count".into(),
                json!(result.unit_ids.iter().map(Vec::len).sum::<usize>()),
            );
            transition
                .metadata
                .insert("extraction_errors_count".into(), json!(0));
            Ok(transition)
        }
        TaskKind::Consolidation => {
            Transition::completed(&engine.run_queued_consolidation(bank, op, ctx).await?)
        }
        TaskKind::MentalModelRefresh => {
            match Box::pin(engine.run_queued_mental_model_refresh(bank, op, ctx)).await? {
                QueuedMentalModelRefresh::Completed { result } => Transition::completed(&result),
                QueuedMentalModelRefresh::Deferred { at } => {
                    Ok(Transition::new(OperationOutcome::Retry {
                        at,
                        message: None,
                        consume_retry: false,
                    }))
                }
            }
        }
        TaskKind::FileRetain => {
            Transition::completed(&Box::pin(engine.run_queued_file_retain(bank, op, ctx)).await?)
        }
        TaskKind::DeleteDocuments => {
            Transition::completed(&engine.run_queued_delete_documents(bank, op, ctx).await?)
        }
        TaskKind::DocumentExport
        | TaskKind::DocumentImport
        | TaskKind::BankExport
        | TaskKind::BankImport
        | TaskKind::BankClone => {
            Transition::completed(&Box::pin(engine.run_queued_transfer(bank, op, ctx)).await?)
        }
        TaskKind::SessionSync => match Box::pin(engine.run_session_sync(bank, op, ctx)).await? {
            Some(at) => Ok(Transition::new(OperationOutcome::Retry {
                at,
                message: None,
                consume_retry: false,
            })),
            None => Transition::completed(&json!({})),
        },
        TaskKind::KnowledgeIngest => Transition::completed(
            &Box::pin(engine.run_queued_knowledge_ingest(bank, op, ctx)).await?,
        ),
        TaskKind::Webhook => webhook::deliver(sender, engine, schema, op, ctx).await,
        TaskKind::VectorMaintenance => Transition::completed(
            &json!({"indexes_built":engine.store.maintain_vector_indexes(schema,bank).await?}),
        ),
        TaskKind::GraphMaintenance => maintenance::graph_task(engine, schema, op, ctx).await,
    }
}
fn jitter(seconds: u64) -> Duration {
    let fraction = u64::try_from(Uuid::new_v4().as_u128() % 1000).unwrap_or(0);
    Duration::from_millis(seconds.saturating_mul(500 + fraction))
}
fn after(delay: Duration) -> Result<Timestamp> {
    Timestamp::now()
        .checked_add(delay)
        .map_err(|error| anyhow::Error::from(error).into())
}
/// Whether no connection to the LLM provider could be opened. Failures after connecting
/// (timeouts, dropped requests, error replies) are excluded: the input itself may cause
/// them, so they must keep consuming the retry budget (D-117).
fn provider_unreachable(error: &Error) -> bool {
    let Error::Other(error) = error else {
        return false;
    };
    // Rig leaves the transport error out of its source chain.
    let Some(ProviderError::Http(transport)) = error.downcast_ref::<ProviderError>() else {
        return false;
    };
    let transport: &(dyn std::error::Error + 'static) = transport.as_ref();
    std::iter::successors(Some(transport), |error| error.source()).any(|error| {
        error
            .downcast_ref::<reqwest::Error>()
            .is_some_and(reqwest::Error::is_connect)
    })
}
fn failure(config: &HindsightConfig, op: &AsyncOperation, error: &Error) -> Result<Transition> {
    let message = error
        .to_string()
        .chars()
        .take(MAX_ERROR_CHARS)
        .collect::<String>();
    let mut metadata = JsonObject::new();
    let outcome = match error {
        Error::Cancelled => OperationOutcome::Cancelled(message),
        Error::Replan => {
            let count = op
                .result_metadata
                .get("append_conflict_defers")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .saturating_add(1);
            metadata.insert("append_conflict_defers".into(), json!(count));
            let delay = 2_u64
                .saturating_mul(1_u64 << count.saturating_sub(1).min(8))
                .min(300);
            OperationOutcome::Retry {
                at: after(jitter(delay))?,
                message: None,
                consume_retry: false,
            }
        }
        Error::ProviderDeferred { retry_after, .. } => OperationOutcome::Retry {
            at: after(*retry_after)?,
            message: None,
            consume_retry: false,
        },
        // D-117: the queued input is durable, so wait for the model to come back.
        _ if op.operation_type == "retain" && provider_unreachable(error) => {
            let count = op
                .result_metadata
                .get("provider_outage_defers")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .saturating_add(1);
            metadata.insert("provider_outage_defers".into(), json!(count));
            // Jitter scales by 0.5–1.5, so a wait never exceeds five minutes.
            let delay = 15_u64
                .saturating_mul(1_u64 << count.saturating_sub(1).min(4))
                .min(200);
            OperationOutcome::Retry {
                at: after(jitter(delay))?,
                message: Some(message),
                consume_retry: false,
            }
        }
        Error::Overloaded(_) => {
            let count = op
                .result_metadata
                .get("store_backpressure_defers")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .saturating_add(1);
            metadata.insert("store_backpressure_defers".into(), json!(count));
            if count <= 180 {
                OperationOutcome::Retry {
                    at: after(Duration::from_secs(
                        u64::try_from(config.backpressure_defer_seconds).unwrap_or(120),
                    ))?,
                    message: Some(message),
                    consume_retry: false,
                }
            } else {
                OperationOutcome::Failed(message)
            }
        }
        Error::ProviderContentPolicy
        | Error::ProviderAuth { .. }
        | Error::BadRequest(_)
        | Error::Validation(_)
        | Error::NotFound(_)
        | Error::Forbidden(_)
        | Error::Unauthorized(_, _)
        | Error::Gone(_) => OperationOutcome::Failed(message),
        _ if op.operation_type == "consolidation" => OperationOutcome::Retry {
            at: after(Duration::from_secs(
                5_u64
                    .saturating_mul(
                        1_u64 << u32::try_from(op.retry_count).unwrap_or_default().min(9),
                    )
                    .min(1800),
            ))?,
            message: Some(message),
            consume_retry: true,
        },
        _ if i64::from(op.retry_count) < config.worker_max_retries => OperationOutcome::Retry {
            at: after(Duration::from_secs(
                u64::try_from(config.worker_task_retry_backoff_seconds).unwrap_or(60),
            ))?,
            message: Some(message),
            consume_retry: true,
        },
        _ => OperationOutcome::Failed(message),
    };
    Ok(Transition { outcome, metadata })
}

pub(crate) fn will_retry(
    config: &HindsightConfig,
    op: &AsyncOperation,
    error: &Error,
) -> Result<bool> {
    Ok(matches!(
        failure(config, op, error)?.outcome,
        OperationOutcome::Retry { .. }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hs_core::types::OperationStatus;

    #[test]
    fn notification_batches_deduplicate_and_respect_tenant_scope() {
        let schemas = vec!["a".into(), "b".into()];
        let mut seen = HashMap::new();
        let names = [Some("b".into()), Some("a".into()), Some("b".into())];
        assert_eq!(
            notification_targets(names.into_iter(), &schemas, &mut seen),
            Some(vec!["b".into(), "a".into()])
        );
        assert_eq!(schemas, ["a", "b"]);
        assert_eq!(
            notification_targets([Some("b".into())].into_iter(), &schemas, &mut seen),
            Some(vec![])
        );
        assert_eq!(
            notification_targets([Some("other".into())].into_iter(), &schemas, &mut seen),
            Some(vec![])
        );
        assert_eq!(
            notification_targets([None].into_iter(), &schemas, &mut seen),
            None
        );
    }

    fn slots(first: [usize; 6]) -> SlotCounts {
        let mut counts = SlotCounts::default();
        counts[..first.len()].copy_from_slice(&first);
        counts
    }

    #[test]
    fn reservations_preserve_capacity_for_other_job_types() {
        let limits = SlotLimits {
            total: 10,
            reservations: slots([2, 0, 0, 1, 0, 0]),
        };
        let counts = slots([3, 0, 0, 0, 0, 2]);
        let slots = limits.available(&counts);
        assert_eq!(slots.total, 5);
        assert_eq!(slots.shared, 4);
        assert_eq!(slots.reserved[TaskKind::Consolidation.index()], 0);
        assert_eq!(slots.reserved[TaskKind::Retain.index()], 1);
    }

    #[test]
    fn slot_probes_only_include_kinds_with_usable_capacity() {
        let all = [
            "consolidation",
            "retain",
            "batch_retain",
            "webhook_delivery",
        ];
        let limits = SlotLimits {
            total: 3,
            reservations: slots([1, 0, 0, 1, 0, 0]),
        };
        let shared_busy = limits.available(&slots([0, 0, 0, 1, 0, 1]));
        assert_eq!(shared_busy.shared, 0);
        assert_eq!(shared_busy.probe_types(&all).as_ref(), ["consolidation"]);
        let shared_free = limits.available(&slots([0, 0, 0, 1, 0, 0]));
        assert_eq!(shared_free.probe_types(&all).as_ref(), all);
        let full = limits.available(&slots([1, 0, 0, 1, 0, 1]));
        assert_eq!(full.total, 0);
        assert_eq!(full.probe_types(&all).as_ref(), [] as [&str; 0]);
    }

    #[tokio::test]
    async fn only_unopened_provider_connections_count_as_outages() {
        let provider = |error: reqwest::Error| {
            Error::Other(anyhow::Error::new(ProviderError::Http(Arc::new(
                rig_core::http_client::Error::Transient(Box::new(error)),
            ))))
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        // The listener accepts the connection but never answers.
        let timeout = reqwest::Client::new()
            .get(&url)
            .timeout(Duration::from_millis(50))
            .send()
            .await
            .unwrap_err();
        assert!(!provider_unreachable(&provider(timeout)));
        drop(listener);
        let refused = reqwest::get(&url).await.unwrap_err();
        assert!(provider_unreachable(&provider(refused)));
        // Another service being down is not a model outage.
        let refused = reqwest::get(&url).await.unwrap_err();
        assert!(!provider_unreachable(&Error::Other(refused.into())));
        assert!(!provider_unreachable(&Error::Upstream("fixture".into())));
    }

    #[derive(Clone, Default)]
    struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Captured {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn unfinished_operations_report_their_reason() {
        let logged = |outcome: OperationOutcome, cause: Option<&str>| {
            let output = Captured::default();
            let writer = output.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_writer(move || writer.clone())
                .finish();
            tracing::subscriber::with_default(subscriber, || {
                log_unfinished(&operation(), &outcome, cause, Duration::from_secs(1));
            });
            let bytes = output.0.lock().unwrap().clone();
            String::from_utf8(bytes).unwrap()
        };
        let retry = |message: Option<&str>| OperationOutcome::Retry {
            at: Timestamp::now(),
            message: message.map(str::to_owned),
            consume_retry: true,
        };
        let failed = logged(OperationOutcome::Failed("wall-clock timeout".into()), None);
        for part in [
            "ERROR",
            "wall-clock timeout",
            "operation=retain",
            "bank=bank",
        ] {
            assert!(failed.contains(part), "{part} missing from {failed}");
        }
        let retried = logged(retry(Some("model unreachable")), None);
        assert!(retried.contains("WARN") && retried.contains("model unreachable"));
        // Deferrals store no message, so their cause would otherwise be lost.
        let deferred = logged(retry(None), Some("rate limited"));
        assert!(deferred.contains("INFO") && deferred.contains("rate limited"));
        assert_eq!(
            logged(OperationOutcome::Completed(JsonObject::new()), None),
            ""
        );
    }

    fn operation() -> AsyncOperation {
        AsyncOperation {
            operation_id: Uuid::nil(),
            bank_id: "bank".into(),
            operation_type: "retain".into(),
            status: OperationStatus::Processing,
            created_at: Timestamp::now(),
            updated_at: Timestamp::now(),
            completed_at: None,
            error_message: None,
            result_metadata: JsonObject::new(),
            worker_id: None,
            claimed_at: None,
            retry_count: 0,
            task_payload: None,
            next_retry_at: None,
            serialization_key: None,
        }
    }

    #[test]
    fn typed_deferrals_and_failures_preserve_retry_budget() {
        let config = HindsightConfig::default();
        let mut op = operation();
        let conflict = failure(&config, &op, &Error::Replan).unwrap();
        assert_eq!(conflict.metadata["append_conflict_defers"], 1);
        assert!(matches!(
            conflict.outcome,
            OperationOutcome::Retry {
                consume_retry: false,
                message: None,
                ..
            }
        ));
        op.result_metadata = conflict.metadata;
        let second = failure(&config, &op, &Error::Replan).unwrap();
        assert_eq!(second.metadata["append_conflict_defers"], 2);
        let impossible = crate::engine::buffer_units(256 * 1024 * 1024, 128).unwrap_err();
        assert!(matches!(
            failure(&config, &op, &impossible).unwrap().outcome,
            OperationOutcome::Failed(_)
        ));
        let overloaded = Error::Overloaded("fixture".into());
        let deferred = failure(&config, &op, &overloaded).unwrap();
        assert_eq!(deferred.metadata["store_backpressure_defers"], 1);
        assert!(matches!(
            deferred.outcome,
            OperationOutcome::Retry {
                consume_retry: false,
                ..
            }
        ));
        op.result_metadata
            .insert("store_backpressure_defers".into(), json!(180));
        assert!(matches!(
            failure(&config, &op, &overloaded).unwrap().outcome,
            OperationOutcome::Failed(_)
        ));
        assert!(matches!(
            failure(&config, &op, &Error::Cancelled).unwrap().outcome,
            OperationOutcome::Cancelled(_)
        ));
        assert!(matches!(
            failure(&config, &op, &Error::BadRequest("fixture".into()))
                .unwrap()
                .outcome,
            OperationOutcome::Failed(_)
        ));
        let upstream = Error::Upstream("fixture".into());
        assert!(matches!(
            failure(&config, &op, &upstream).unwrap().outcome,
            OperationOutcome::Retry {
                consume_retry: true,
                ..
            }
        ));
        op.retry_count = i32::try_from(config.worker_max_retries).unwrap();
        assert!(matches!(
            failure(&config, &op, &upstream).unwrap().outcome,
            OperationOutcome::Failed(_)
        ));
        op.operation_type = "consolidation".into();
        assert!(will_retry(&config, &op, &upstream).unwrap());
        assert!(!will_retry(&config, &op, &Error::ProviderContentPolicy).unwrap());
        assert!(
            !will_retry(
                &config,
                &op,
                &Error::ProviderAuth {
                    status: 401,
                    source: anyhow::anyhow!("fixture")
                }
            )
            .unwrap()
        );
        let deferred = Error::ProviderDeferred {
            retry_after: Duration::from_secs(12),
            reason: "fixture quota".into(),
            source: anyhow::anyhow!("fixture"),
        };
        assert!(matches!(
            failure(&config, &op, &deferred).unwrap().outcome,
            OperationOutcome::Retry {
                message: None,
                consume_retry: false,
                ..
            }
        ));
    }
}
