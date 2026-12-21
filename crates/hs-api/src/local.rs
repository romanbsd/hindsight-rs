//! Stable Rust cannot express a Send bound on the future of a higher-ranked
//! `AsyncFnOnce` transaction callback (D-090, D-094). Keep those handlers on a bounded
//! `LocalSet`, while ordinary Send handlers run on Axum's multithreaded runtime.

use crate::{ApiError, AppState};
use axum::{
    extract::{FromRequest, FromRequestParts, Request},
    handler::Handler,
    response::{IntoResponse, Response},
};
use hs_core::Error;
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{mpsc, oneshot},
    task::{JoinHandle, JoinSet, LocalSet},
};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

type LocalFuture = Pin<Box<dyn Future<Output = ()> + 'static>>;
type Job = Box<dyn FnOnce() -> Option<LocalFuture> + Send>;
const ACTIVE_LIMIT: usize = 256;
const QUEUE_LIMIT: usize = 256;

#[derive(Clone)]
pub(crate) struct LocalExecutor {
    sender: mpsc::Sender<Job>,
    shutdown: CancellationToken,
    task: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl LocalExecutor {
    pub fn new() -> hs_core::Result<Self> {
        let runtime =
            tokio::runtime::Handle::try_current().map_err(|error| Error::Other(error.into()))?;
        let (sender, receiver) = mpsc::channel(QUEUE_LIMIT);
        let shutdown = CancellationToken::new();
        let stop = shutdown.clone();
        // One blocking worker owns the LocalSet for the lifetime of this router.
        // Async DB/model operations continue on the existing Tokio runtime.
        let task = tokio::task::spawn_blocking(move || {
            runtime.block_on(LocalSet::new().run_until(dispatch(receiver, stop)));
        });
        Ok(Self {
            sender,
            shutdown,
            task: Arc::new(Mutex::new(Some(task))),
        })
    }

    pub async fn stop(&self) -> hs_core::Result<()> {
        self.shutdown.cancel();
        let task = self
            .task
            .lock()
            .map_err(|_| Error::BadRequest("Local executor lock poisoned".into()))?
            .take();
        if let Some(task) = task {
            task.await.map_err(|error| Error::Other(error.into()))?;
        }
        Ok(())
    }

    pub(crate) async fn call<F, Fut>(&self, factory: F) -> Response
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Response> + 'static,
    {
        match self.execute(factory).await {
            Ok(response) => response,
            Err(error) => ApiError(error).into_response(),
        }
    }

    pub(crate) async fn execute<T, F, Fut>(&self, factory: F) -> hs_core::Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = T> + 'static,
    {
        let (sender, receiver) = oneshot::channel();
        let job = deferred_job(sender, factory, tracing::Span::current());
        if !tokio::time::timeout(Duration::from_secs(5), self.sender.send(job))
            .await
            .is_ok_and(|result| result.is_ok())
        {
            return Err(Error::Overloaded("HTTP operation executor is busy".into()));
        }
        receiver
            .await
            .map_err(|_| Error::Other(anyhow::anyhow!("HTTP operation executor stopped")))
    }
}

fn deferred_job<T, F, Fut>(mut sender: oneshot::Sender<T>, factory: F, span: tracing::Span) -> Job
where
    T: Send + 'static,
    F: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = T> + 'static,
{
    Box::new(move || {
        if sender.is_closed() {
            return None;
        }
        Some(Box::pin(
            async move {
                if sender.is_closed() {
                    return;
                }
                tokio::select! {
                    response=factory()=>{let _=sender.send(response);},
                    ()=sender.closed()=>{}
                }
            }
            .instrument(span),
        ))
    })
}

async fn dispatch(mut receiver: mpsc::Receiver<Job>, stop: CancellationToken) {
    let mut active = JoinSet::new();
    loop {
        tokio::select! {
            ()=stop.cancelled()=>{receiver.close();break;}
            job=receiver.recv(),if active.len()<ACTIVE_LIMIT=>{
                if let Some(job)=job {
                    if let Some(future) = job() { active.spawn_local(future); }
                }else{break;}
            }
            result=active.join_next(),if !active.is_empty()=>{
                if let Some(Err(error))=result {tracing::error!(%error,"HTTP operation task failed");}
            }
        }
    }
    // Router shutdown follows draining HTTP. If explicitly closed early, queued
    // calls are rejected and already active calls finish or observe disconnect.
    drop(receiver);
    while let Some(result) = active.join_next().await {
        if let Err(error) = result {
            tracing::error!(%error,"HTTP operation task failed");
        }
    }
}

/// Handler adapter used only for non-Send engine futures.
#[derive(Clone)]
pub(crate) struct Local<H>(H);
pub(crate) fn local<H>(handler: H) -> Local<H> {
    Local(handler)
}

macro_rules! local_handler {
    ([$($part:ident),*],$last:ident)=>{
        #[allow(non_snake_case,unused_mut)]
        impl<H,Fut,R,M,$($part,)*$last> Handler<(M,$($part,)*$last,),Arc<AppState>> for Local<H>
        where H:FnOnce($($part,)*$last)->Fut+Clone+Send+Sync+'static,
              Fut:Future<Output=R>+'static,
              R:IntoResponse,
              $($part:FromRequestParts<Arc<AppState>>+'static,)*
              $last:FromRequest<Arc<AppState>,M>+'static,
              M:'static,
        {
            type Future=Pin<Box<dyn Future<Output=Response>+Send>>;
            fn call(self,request:Request,state:Arc<AppState>)->Self::Future{
                Box::pin(async move{
                    let worker_state=state.clone();
                    state.local_executor.call(move||async move{
                        let state=worker_state;
                        let (mut parts,body)=request.into_parts();
                        $(
                            let $part=match $part::from_request_parts(&mut parts,&state).await{
                                Ok(value)=>value,
                                Err(rejection)=>return rejection.into_response(),
                            };
                        )*
                        let $last=match $last::from_request(Request::from_parts(parts,body),&state).await{
                            Ok(value)=>value,
                            Err(rejection)=>return rejection.into_response(),
                        };
                        self.0($($part,)*$last).await.into_response()
                    }).await
                })
            }
        }
    };
}
local_handler!([], A);
local_handler!([A], B);
local_handler!([A, B], C);
local_handler!([A, B, C], D);

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use tokio::sync::Notify;
    #[tokio::test]
    async fn cancelled_queued_job_never_constructs_its_future() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (sender, mut queued) = mpsc::channel(1);
        let executor = LocalExecutor {
            sender,
            shutdown: CancellationToken::new(),
            task: Arc::new(Mutex::new(None)),
        };
        let constructed = Arc::new(AtomicBool::new(false));
        let flag = constructed.clone();
        let caller = tokio::spawn(async move {
            executor
                .execute(move || {
                    flag.store(true, Ordering::SeqCst);
                    std::future::ready(())
                })
                .await
        });
        let job = queued.recv().await.unwrap();
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
        assert!(job().is_none());
        assert!(!constructed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn local_tasks_can_be_cancelled_and_drained() {
        let executor = LocalExecutor::new().unwrap();
        let started = Arc::new(Notify::new());
        let cancelled = CancellationToken::new();
        let task = {
            let executor = executor.clone();
            let started = started.clone();
            let guard = cancelled.clone().drop_guard();
            tokio::spawn(async move {
                executor
                    .call(move || async move {
                        let _guard = guard;
                        started.notify_one();
                        std::future::pending::<Response>().await
                    })
                    .await
            })
        };
        started.notified().await;
        task.abort();
        tokio::time::timeout(Duration::from_secs(2), cancelled.cancelled())
            .await
            .unwrap();
        let response = executor
            .call(|| async {
                // Rc makes this future non-Send across the await.
                let data = std::rc::Rc::new(StatusCode::OK);
                tokio::task::yield_now().await;
                (*data).into_response()
            })
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        executor.stop().await.unwrap();
    }
}

#[cfg(test)]
mod pass_benchmark {
    use super::*;
    use hs_core::{Result, config::HindsightConfig};
    use hs_store::{PgStore, PgTx, Schema};
    use std::time::Instant;

    async fn executor_trial(
        executor: &LocalExecutor,
        concurrency: usize,
        local: bool,
    ) -> std::time::Duration {
        let start = Instant::now();
        let mut tasks = JoinSet::new();
        for _ in 0..concurrency {
            let executor = executor.clone();
            tasks.spawn(async move {
                for _ in 0..250 {
                    let response = if local {
                        executor
                            .call(|| async {
                                tokio::task::yield_now().await;
                                axum::Json(42).into_response()
                            })
                            .await
                    } else {
                        tokio::task::yield_now().await;
                        axum::Json(42).into_response()
                    };
                    assert_eq!(response.status(), axum::http::StatusCode::OK);
                }
            });
        }
        while let Some(result) = tasks.join_next().await {
            result.unwrap();
        }
        start.elapsed()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "release concurrent local executor comparison"]
    async fn benchmark_http_pass2_executor() {
        let executor = LocalExecutor::new().unwrap();
        for concurrency in [1, 4, 16, 64] {
            let mut base = Vec::new();
            let mut direct = Vec::new();
            for trial in 0..5 {
                for local in [trial % 2 == 0, trial % 2 != 0] {
                    let elapsed = executor_trial(&executor, concurrency, local).await;
                    if local {
                        base.push(elapsed);
                    } else {
                        direct.push(elapsed);
                    }
                }
            }
            base.sort_unstable();
            direct.sort_unstable();
            eprintln!(
                "17 executor concurrency={concurrency}, 250 calls per task: {:?} -> {:?}",
                base[2], direct[2]
            );
        }
        executor.stop().await.unwrap();
    }

    // Prototype: owning the transaction in the callback makes its future Send
    // on stable Rust, at the cost of returning the transaction with its value.
    async fn owned_commit<T, F, Fut>(
        store: &PgStore,
        schema: &Schema<'_>,
        bank: &str,
        write: F,
    ) -> Result<T>
    where
        F: FnOnce(PgTx) -> Fut + Send,
        Fut: Future<Output = Result<(PgTx, T)>> + Send,
    {
        fn db(error: sqlx::Error) -> Error {
            Error::Other(error.into())
        }
        let mut tx = store.pool().begin().await.map_err(db)?;
        sqlx::query("SELECT pg_advisory_xact_lock(hashtext('bank:' || $1 || ':' || $2))")
            .bind(schema.as_str())
            .bind(bank)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let (tx, value) = write(tx).await?;
        tx.commit().await.map_err(db)?;
        Ok(value)
    }

    async fn local_increment(
        executor: &LocalExecutor,
        store: Arc<PgStore>,
        name: String,
        sql: String,
    ) {
        let response = executor
            .call(move || async move {
                let schema = Schema::new(&name).unwrap();
                let result = store
                    .with_bank_commit(&schema, "bank", async |tx| {
                        sqlx::query_scalar::<_, i32>(sqlx::AssertSqlSafe(sql.clone()))
                            .fetch_one(&mut **tx)
                            .await
                            .map_err(|error| Error::Other(error.into()))
                    })
                    .await
                    .unwrap();
                axum::Json(result).into_response()
            })
            .await;
        assert_eq!(response.status(), axum::http::StatusCode::OK);
    }

    async fn execute_sql(store: &PgStore, sql: String) {
        sqlx::query(sqlx::AssertSqlSafe(sql))
            .execute(store.pool())
            .await
            .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "release benchmark with disposable PostgreSQL 18"]
    async fn benchmark_http_send_transaction() {
        let config = HindsightConfig {
            database_url: Some(std::env::var("HINDSIGHT_STORAGE_TEST_URL").unwrap()),
            db_pool_min_size: 0,
            ..Default::default()
        };
        let store = Arc::new(PgStore::connect(&config).await.unwrap());
        let name = format!("hs_send_{}", uuid::Uuid::new_v4().simple());
        let schema = Schema::new(&name).unwrap();
        execute_sql(
            &store,
            format!("CREATE SCHEMA {}", hs_store::quote_ident(&name)),
        )
        .await;
        let table = schema.qualify("counter");
        execute_sql(&store, format!("CREATE TABLE {table}(n int NOT NULL);")).await;
        execute_sql(&store, format!("INSERT INTO {table} VALUES (0)")).await;
        let sql = format!("UPDATE {table} SET n=n+1 RETURNING n");
        let executor = LocalExecutor::new().unwrap();
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..4 {
            for baseline in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..200 {
                    if baseline {
                        local_increment(&executor, store.clone(), name.clone(), sql.clone()).await;
                    } else {
                        let result = owned_commit(&store, &schema, "bank", |mut tx| {
                            let sql = &sql;
                            async move {
                                let n =
                                    sqlx::query_scalar::<_, i32>(sqlx::AssertSqlSafe(sql.clone()))
                                        .fetch_one(&mut *tx)
                                        .await
                                        .map_err(|error| Error::Other(error.into()))?;
                                Ok((tx, n))
                            }
                        })
                        .await
                        .unwrap();
                        assert!(result > 0);
                    }
                }
                if baseline {
                    old.push(start.elapsed());
                } else {
                    new.push(start.elapsed());
                }
            }
        }
        old.sort();
        new.sort();
        assert_eq!(
            sqlx::query_scalar::<_, i32>(sqlx::AssertSqlSafe(format!("SELECT n FROM {table}")))
                .fetch_one(store.pool())
                .await
                .unwrap(),
            1600
        );
        eprintln!(
            "16 200 bank transactions, median: {:?} -> {:?}",
            old[2], new[2]
        );
        // The prototype must preserve rollback on callback failure.
        let failed = owned_commit::<(), _, _>(&store, &schema, "bank", |mut tx| {
            let sql = &sql;
            async move {
                sqlx::query(sqlx::AssertSqlSafe(sql.clone()))
                    .execute(&mut *tx)
                    .await
                    .unwrap();
                Err(Error::Cancelled)
            }
        })
        .await;
        assert!(matches!(failed, Err(Error::Cancelled)));
        assert_eq!(
            sqlx::query_scalar::<_, i32>(sqlx::AssertSqlSafe(format!("SELECT n FROM {table}")))
                .fetch_one(store.pool())
                .await
                .unwrap(),
            1600
        );
        executor.stop().await.unwrap();
        execute_sql(
            &store,
            format!("DROP SCHEMA {} CASCADE", hs_store::quote_ident(&name)),
        )
        .await;
    }
}

#[cfg(test)]
mod cancelled_benchmark {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn previous_job(mut sender: oneshot::Sender<()>) -> Job {
        let span = tracing::Span::current();
        Box::new(move || {
            Some(Box::pin(
                async move {
                    if sender.is_closed() {
                        return;
                    }
                    tokio::select! {
                        ()=std::future::ready(())=>{let _=sender.send(());},
                        ()=sender.closed()=>{}
                    }
                }
                .instrument(span),
            ))
        })
    }

    #[tokio::test]
    #[ignore = "release benchmark of cancelling already queued MCP local work"]
    async fn benchmark_mcp_pass3_cancelled_jobs() {
        LocalSet::new().run_until(async {
            for count in [1000,10000] {
                for cancelled_percent in [0,50,100] {
                    let mut times=[Vec::new(),Vec::new()];
                    for round in 0..5 {
                        for skip in [round%2==0,round%2!=0] {
                            let mut kept=Vec::new();
                            let jobs=(0..count).map(|index| {
                                let (sender,receiver)=oneshot::channel();
                                if index % 100 < cancelled_percent {drop(receiver);} else {kept.push(receiver);}
                                if skip {deferred_job(sender,||std::future::ready(()),tracing::Span::current())}else{previous_job(sender)}
                            }).collect::<Vec<_>>();
                            let start=Instant::now();
                            let mut active=JoinSet::new();
                            for job in jobs {
                                if let Some(future)=job() {black_box(active.spawn_local(future));}
                                if active.len()>=ACTIVE_LIMIT {active.join_next().await.unwrap().unwrap();}
                            }
                            while let Some(result)=active.join_next().await {result.unwrap();}
                            times[usize::from(skip)].push(start.elapsed());
                            for receiver in kept {receiver.await.unwrap();}
                        }
                    }
                    for sample in &mut times { sample.sort(); }
                    eprintln!("pass3 17 {count} queued jobs cancelled {cancelled_percent}% previous -> skip {:?} -> {:?}",times[0][2],times[1][2]);
                }
            }
        }).await;
    }
}
