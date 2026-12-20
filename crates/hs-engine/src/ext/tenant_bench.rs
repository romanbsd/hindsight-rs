//! Compare original linear/static and bounded provisioning cache paths.
use super::*;
use std::{
    hint::black_box,
    sync::Mutex,
    time::{Duration, Instant},
};

fn median(mut run: impl FnMut(bool)) -> [Duration; 2] {
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..7 {
        for candidate in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            run(candidate);
            times[usize::from(candidate)].push(start.elapsed());
        }
    }
    for samples in &mut times {
        samples.sort_unstable();
    }
    [times[0][3], times[1][3]]
}

#[test]
#[ignore = "release benchmark"]
fn doc13_pass1_benchmark_static_keys_and_cache() {
    benchmark_static_keys();
    benchmark_provisioning_cache();
}

fn benchmark_static_keys() {
    for count in [1, 64, 4096] {
        let mut keys = Vec::new();
        let mut index = HashMap::<_, Vec<_>>::new();
        for i in 0..count {
            let hash = digest(&format!("fixture-key-{i}"));
            let tenant = TenantContext::new(format!("user_{i}"));
            keys.push((hash, tenant.clone()));
            index
                .entry(digest_id(&hash))
                .or_default()
                .push((hash, tenant));
        }
        let miss = digest("missing-key");
        let probes: Vec<_> = (0..4096)
            .map(|i| {
                if i % 7 == 0 {
                    miss
                } else {
                    keys[(i * 29) % count].0
                }
            })
            .collect();
        let linear = |digest: &[u8; 32]| {
            keys.iter()
                .find(|(key, _)| bool::from(key.ct_eq(digest)))
                .map(|(_, tenant)| tenant)
        };
        let indexed = |digest: &[u8; 32]| {
            let bucket = if index.len() == 1 {
                index.values().next()
            } else {
                index.get(&digest_id(digest))
            };
            bucket
                .into_iter()
                .flatten()
                .find(|(key, _)| bool::from(key.ct_eq(digest)))
                .map(|(_, tenant)| tenant)
        };
        for probe in &probes {
            assert_eq!(linear(probe), indexed(probe));
        }
        let [old, new] = median(|candidate| {
            for probe in &probes {
                black_box(if candidate {
                    indexed(black_box(probe))
                } else {
                    linear(black_box(probe))
                });
            }
        });
        eprintln!("doc13 pass1 12 {count} keys, 4096 hit/miss lookups: {old:?} -> {new:?}");
    }
}

fn benchmark_provisioning_cache() {
    let moka = moka::sync::Cache::new(4096);
    let fifo = Mutex::new(TenantCache::new(4096));
    let old = Mutex::new(HashMap::new());
    for i in 0..4096 {
        let name = format!("user_{i}");
        let cell = Arc::new(OnceCell::new_with(Some(())));
        old.lock().unwrap().insert(name.clone(), cell.clone());
        moka.insert(name.clone(), cell);
        fifo.lock().unwrap().cell(&name).set(()).unwrap();
    }
    moka.run_pending_tasks();
    let probes: Vec<_> = (0..50_000).map(|i| format!("user_{}", i % 4096)).collect();
    let [old_time, new_time] = median(|candidate| {
        for probe in &probes {
            let ready = if candidate {
                fifo.lock()
                    .unwrap()
                    .get(black_box(probe))
                    .is_some_and(|cell| cell.initialized())
            } else {
                old.lock()
                    .unwrap()
                    .get(black_box(probe))
                    .is_some_and(|cell| cell.initialized())
            };
            assert!(ready);
        }
    });
    let [_, moka_time] = median(|candidate| {
        for probe in &probes {
            let ready = if candidate {
                moka.get(black_box(probe))
                    .is_some_and(|cell| cell.initialized())
            } else {
                old.lock()
                    .unwrap()
                    .get(black_box(probe))
                    .is_some_and(|cell| cell.initialized())
            };
            assert!(ready);
        }
    });
    eprintln!(
        "doc13 pass1 11 50000 initialized hits: original {old_time:?}, moka {moka_time:?}, FIFO {new_time:?}"
    );
    let mut misses = [0usize; 3];
    for _ in 0..8 {
        for i in 4096..4608 {
            let name = format!("user_{i}");
            if !old.lock().unwrap().contains_key(&name) {
                misses[0] += 1;
            }
            let cell = moka.get_with_by_ref(name.as_str(), || {
                misses[1] += 1;
                Arc::new(OnceCell::new_with(Some(())))
            });
            assert!(cell.initialized());
            let cell = fifo.lock().unwrap().cell(&name);
            if !cell.initialized() {
                misses[2] += 1;
                cell.set(()).unwrap();
            }
        }
        moka.run_pending_tasks();
    }
    eprintln!(
        "doc13 pass1 11 late tenants, 4096 accesses: original {} provisions, moka {}, FIFO {}",
        misses[0], misses[1], misses[2]
    );
    assert_eq!(misses[2], 512);
}

#[tokio::test]
#[ignore = "release benchmark"]
async fn doc13_pass2_benchmark_tenant_readiness_and_catalog() {
    let config = HindsightConfig {
        database_schema: "bench".into(),
        ..Default::default()
    };
    let runtime = TenantRuntime::new(built_in_tenant(&config).unwrap(), 3);
    let ctx = RequestContext::internal("bench");
    let cache = Mutex::new(TenantCache::new(4096));
    cache.lock().unwrap().cell("bench").set(()).unwrap();
    runtime.single.as_ref().unwrap().1.set(()).unwrap();
    let times = median(|new| {
        for _ in 0..100_000 {
            let ready = if new {
                runtime.ready(black_box(&ctx))
            } else {
                cache
                    .lock()
                    .unwrap()
                    .get(black_box("bench"))
                    .unwrap()
                    .initialized()
            };
            assert!(black_box(ready));
        }
    });
    eprintln!(
        "doc13 pass2 12 100000 built-in readiness checks: {:?} -> {:?}",
        times[0], times[1]
    );
    let config = HindsightConfig {
        tenant_extension: Some("static-keys".into()),
        tenant_users: Some(
            (0..256)
                .map(|i| format!("user_{i}:key_{i}"))
                .collect::<Vec<_>>()
                .join(","),
        ),
        ..Default::default()
    };
    let keys = StaticKeys::new(&config).unwrap();
    let mut times = [vec![], vec![]];
    for round in 0..7 {
        for new in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            for _ in 0..500 {
                if new {
                    let names: Vec<_> = keys
                        .static_schema_names()
                        .unwrap()
                        .iter()
                        .map(String::as_str)
                        .collect();
                    black_box(names);
                } else {
                    let tenants = keys.list_tenants().await.unwrap();
                    let names: Vec<_> = tenants
                        .iter()
                        .map(|tenant| tenant.schema.as_str())
                        .collect();
                    black_box(names);
                }
            }
            times[usize::from(new)].push(start.elapsed());
        }
    }
    for values in &mut times {
        values.sort_unstable();
    }
    eprintln!(
        "doc13 pass2 12 500 worker catalog reads, 256 tenants: {:?} -> {:?}",
        times[0][3], times[1][3]
    );
}

#[test]
#[ignore = "release benchmark"]
fn doc13_pass3_benchmark_tenant_identity_and_membership() {
    let tenant = TenantContext {
        schema: "tenant_example".into(),
        tenant_id: Some("tenant_identity".into()),
        api_key_id: Some("0011223344556677".into()),
    };
    let legacy = (
        tenant.schema.clone(),
        tenant.tenant_id.as_deref().map(str::to_owned),
        tenant.api_key_id.as_deref().map(str::to_owned),
    );
    let times = median(|new| {
        for _ in 0..100_000 {
            if new {
                black_box(black_box(&tenant).clone());
            } else {
                black_box(black_box(&legacy).clone());
            }
        }
    });
    eprintln!(
        "doc13 pass3 11 100000 authenticated identities: {:?} -> {:?}",
        times[0], times[1]
    );
    for count in [16, 256, 4096] {
        let config = HindsightConfig {
            tenant_extension: Some("static-keys".into()),
            tenant_users: Some(
                (0..count)
                    .map(|i| format!("user_{i}:key_{i}"))
                    .collect::<Vec<_>>()
                    .join(","),
            ),
            ..Default::default()
        };
        let keys = StaticKeys::new(&config).unwrap();
        let names = keys.static_schema_names().unwrap();
        let probes: Vec<_> = (0..10_000)
            .map(|i| {
                if i % 3 == 0 {
                    "unknown".to_owned()
                } else {
                    names[i % count].clone()
                }
            })
            .collect();
        let times = median(|new| {
            for name in &probes {
                let exists = if new {
                    keys.may_discover_schema(black_box(name))
                } else {
                    names.iter().any(|schema| schema == black_box(name))
                };
                assert_eq!(black_box(exists), name != "unknown");
            }
        });
        eprintln!(
            "doc13 pass3 11 10000 memberships {count} tenants: {:?} -> {:?}",
            times[0], times[1]
        );
    }
}
