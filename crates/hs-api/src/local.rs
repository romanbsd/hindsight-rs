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
