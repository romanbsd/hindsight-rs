//! Compare session authorization metadata and validator tool-list preparation.
use super::super::catalog::{ToolId, listed_tools};
use super::*;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn measure(mut f: impl FnMut(bool)) -> [Duration; 2] {
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..7 {
        for candidate in [round % 2 == 0, round % 2 != 0] {
            let start = Instant::now();
            f(candidate);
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
fn doc13_pass1_benchmark_mcp_authorization() {
    let ctx = hs_core::RequestContext {
        schema: Some("user_test_tenant".into()),
        tenant_id: Some("test-tenant".into()),
        api_key_id: Some("0011223344556677".into()),
        ..Default::default()
    };
    let bank = "example-bank";
    let owner = SessionOwner::new(&ctx, bank);
    assert!(owner.matches(&ctx, bank));
    assert!(!owner.matches(&ctx, "other-bank"));
    let [old, new] = measure(|candidate| {
        for _ in 0..100_000 {
            let accepted = if candidate {
                owner.matches(black_box(&ctx), black_box(bank))
            } else {
                SessionOwner::new(black_box(&ctx), black_box(bank)) == owner
            };
            assert!(black_box(accepted));
        }
    });
    eprintln!("doc13 pass1 16 session owner 100000 checks: {old:?} -> {new:?}");
    let policy = ToolSet::from_names(None);
    let listed = listed_tools(Mode::Multi, None, policy);
    let [old, new] = measure(|candidate| {
        for _ in 0..100_000 {
            if candidate {
                let mut storage = [""; ToolId::COUNT];
                let names =
                    policy.write_names(black_box(&listed).iter().map(|(id, _)| *id), &mut storage);
                assert_eq!(black_box(names).len(), listed.len());
            } else {
                let names = black_box(&listed)
                    .iter()
                    .filter(|(id, _)| policy.contains(*id))
                    .map(|(id, _)| id.name())
                    .collect::<Vec<_>>();
                assert_eq!(black_box(&names).len(), listed.len());
            }
        }
    });
    eprintln!("doc13 pass1 16 tool names 100000 lists: {old:?} -> {new:?}");
}
