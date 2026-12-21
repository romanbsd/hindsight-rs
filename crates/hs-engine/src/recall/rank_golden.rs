use super::*;
use hs_core::types::FactType;
use serde::Deserialize;
use uuid::Uuid;

#[derive(Deserialize)]
struct Goldens {
    combined: Vec<Combined>,
    fusion: Vec<Fusion>,
    coverage: Vec<Coverage>,
}

#[derive(Deserialize)]
struct Combined {
    now: Timestamp,
    mode: String,
    start: Option<Timestamp>,
    end: Option<Timestamp>,
    mentioned: Option<Timestamp>,
    proof: Option<i32>,
    temporal: Option<f64>,
    base: f64,
    recency: f64,
    #[serde(rename = "combined")]
    total: f64,
}

#[derive(Deserialize)]
struct Fusion {
    mode: String,
    arms: Vec<Vec<u64>>,
    order: Vec<u64>,
    scores: Vec<f64>,
}

#[derive(Deserialize)]
struct Coverage {
    start: Timestamp,
    end: Timestamp,
    limit: usize,
    dates: Vec<[Option<Timestamp>; 3]>,
    order: Vec<u64>,
}

fn fixtures() -> Goldens {
    serde_json::from_str(include_str!("../../tests/golden/recall_scores.json")).unwrap()
}

fn id(n: u64) -> Uuid {
    Uuid::from_u128(u128::from(n))
}

fn candidate(n: u64, source: RecallSource, score: f64) -> RecallCandidate {
    RecallCandidate {
        id: id(n),
        fact_type: FactType::World,
        source,
        score,
    }
}

#[test]
fn combined_scores_match_python_golden() {
    for item in fixtures().combined {
        let unit = RecallRankUnit {
            id: Uuid::nil(),
            fact_type: FactType::World,
            text: String::new(),
            context: None,
            occurred_start: item.start,
            occurred_end: item.end,
            mentioned_at: item.mentioned,
            updated_at: item.now,
            tags: Vec::new(),
            proof_count: item.proof,
            source_memory_ids: None,
            chunk_hint: None,
        };
        let config = HindsightConfig {
            recency_alpha: 0.2,
            recency_decay_function: item.mode,
            ..Default::default()
        };
        assert!((recency(&unit, item.now, &config) - item.recency).abs() < 1e-12);
        assert!(
            (combined(item.base, &unit, item.now, item.temporal, &config) - item.total).abs()
                < 1e-12
        );
    }
}

#[test]
fn fusion_matches_python_golden() {
    let arms = [
        RecallSource::Semantic,
        RecallSource::Keyword,
        RecallSource::Graph,
        RecallSource::Temporal,
    ];
    for fixture in fixtures().fusion {
        let rows = arms
            .into_iter()
            .zip(fixture.arms)
            .flat_map(|(source, rows)| {
                rows.into_iter().rev().enumerate().map(move |(index, n)| {
                    candidate(n, source, f64::from(u32::try_from(index).unwrap()))
                })
            })
            .collect();
        let result = fuse_and_trim(
            rows,
            fixture.mode == "interleave",
            0,
            usize::MAX,
            &Boosts([(1.0, 0.0); 4]),
        )
        .0;
        assert_eq!(
            result.iter().map(|item| item.id).collect::<Vec<_>>(),
            fixture.order.into_iter().map(id).collect::<Vec<_>>()
        );
        for (actual, expected) in result.iter().zip(fixture.scores) {
            assert!((actual.rrf - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn temporal_coverage_matches_python_golden() {
    for fixture in fixtures().coverage {
        let candidates = fixture
            .dates
            .into_iter()
            .enumerate()
            .map(|(index, [occurred_start, mentioned_at, occurred_end])| {
                let ordinal = u32::try_from(index).unwrap();
                TemporalCandidate {
                    candidate: candidate(
                        u64::from(ordinal) + 1,
                        RecallSource::Temporal,
                        1.0 - f64::from(ordinal) * 0.1,
                    ),
                    occurred_start,
                    occurred_end,
                    mentioned_at,
                    parent: None,
                    weight: 1.0,
                }
            })
            .collect();
        let result = coverage(
            candidates,
            TemporalWindow {
                start: fixture.start,
                end: fixture.end,
            },
            fixture.limit,
        );
        assert_eq!(
            result
                .into_iter()
                .map(|row| row.candidate.id)
                .collect::<Vec<_>>(),
            fixture.order.into_iter().map(id).collect::<Vec<_>>()
        );
    }
}
