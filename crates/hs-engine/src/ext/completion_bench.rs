//! Measure additional response copies while completion slots are saturated.
use std::{
    hint::black_box,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};
use tokio::{sync::Semaphore, task::JoinSet};

#[tokio::test]
#[ignore = "release benchmark"]
async fn doc13_pass1_benchmark_completion_backpressure() {
    const COUNT: usize = 128;
    const BYTES: usize = 256 * 1024;
    let input = Arc::new(vec![42_u8; BYTES]);
    for new in [false, true] {
        let slots = Arc::new(Semaphore::new(0));
        let ready = Arc::new(AtomicUsize::new(0));
        let copied = Arc::new(AtomicUsize::new(0));
        let mut tasks = JoinSet::new();
        let started = Instant::now();
        for _ in 0..COUNT {
            let (slots, ready, copied, input) =
                (slots.clone(), ready.clone(), copied.clone(), input.clone());
            tasks.spawn(async move {
                let clone_payload = || {
                    copied.fetch_add(BYTES, Ordering::SeqCst);
                    black_box(input.as_ref().clone())
                };
                let before = (!new).then(clone_payload);
                ready.fetch_add(1, Ordering::SeqCst);
                let _permit = slots.acquire().await.unwrap();
                let payload = before.unwrap_or_else(clone_payload);
                assert_eq!(black_box(payload)[0], 42);
            });
        }
        while ready.load(Ordering::SeqCst) != COUNT {
            tokio::task::yield_now().await;
        }
        let blocked = copied.load(Ordering::SeqCst);
        assert_eq!(blocked, if new { 0 } else { COUNT * BYTES });
        let blocked_time = started.elapsed();
        slots.add_permits(32);
        while let Some(result) = tasks.join_next().await {
            result.unwrap();
        }
        assert_eq!(copied.load(Ordering::SeqCst), COUNT * BYTES);
        eprintln!(
            "doc13 pass1 17 {}: waiting clone bytes {blocked}, prepare {blocked_time:?}, total {:?}",
            if new { "after-slot" } else { "before-slot" },
            started.elapsed()
        );
    }
}
