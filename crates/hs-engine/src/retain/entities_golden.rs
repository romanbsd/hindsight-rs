use super::*;
use serde::Deserialize;
use uuid::Uuid;

#[derive(Deserialize)]
struct Fixture {
    left: String,
    right: String,
    trigram: f64,
    ratio: f64,
    overlap: f64,
    last_seen: Timestamp,
    event_date: Option<Timestamp>,
    r#final: f64,
}

#[test]
fn entity_scores_match_python_golden() {
    let rows: Vec<Fixture> =
        serde_json::from_str(include_str!("../../tests/golden/entity_scores.json")).unwrap();
    for row in rows {
        let left = trigrams(&row.left);
        let right = trigrams(&row.right);
        let union = number(left.union(&right).count());
        let similarity = if union == 0.0 {
            0.0
        } else {
            number(left.intersection(&right).count()) / union
        };
        assert!((similarity - row.trigram).abs() < 1e-12, "{:?}", row.left);
        let lexical = ratio(&row.left, &row.right);
        assert!((lexical - row.ratio).abs() < 1e-12, "{:?}", row.left);
        // The candidate resolver fast-paths identical trigram sets before the
        // weighted score; exercise score() where both implementations use it.
        if similarity < 1.0 {
            let candidate = RetainEntityCandidate {
                input: row.left,
                id: Uuid::nil(),
                canonical_name: row.right,
                last_seen: row.last_seen,
                similarity: similarity_setting(similarity),
            };
            assert!(
                (score(&candidate, row.event_date, lexical, row.overlap) - row.r#final).abs()
                    < 1e-12,
                "{:?}",
                candidate.input
            );
        } else {
            assert!((row.r#final - 1.0).abs() < 1e-12);
        }
    }
}
