use std::{collections::BTreeMap, path::Path};

use hs_models::dates::{TemporalWindow, Text2Date, resolve_code};
use jiff::civil::{Date, DateTime};

#[test]
fn resolves_calendar_periods_open_ends_and_southern_seasons() {
    let anchor: Date = "2024-02-29".parse().unwrap();
    for (code, zone, expected) in [
        ("year -1 now", "UTC", "2023-02-28..2023-02-28"),
        ("year 0 *-02-29", "UTC", "2024-02-29..2024-02-29"),
        ("week -1 weekend", "UTC", "2024-02-24..2024-02-25"),
        ("thu", "UTC", "2024-02-22..2024-02-22"),
        ("last 1 month", "UTC", "2024-01-29..2024-02-29"),
        ("before month 0", "UTC", "..2024-01-31"),
        ("after 2023", "UTC", "2024-01-01.."),
        (
            "after 2023 ; year 0",
            "UTC",
            "2024-01-01..;2024-01-01..2024-12-31",
        ),
        (
            "year 0 spring",
            "Australia/Sydney",
            "2024-09-01..2024-11-30",
        ),
        ("year 0 spring", "UTC", "2024-03-01..2024-05-31"),
        ("year 0 easter", "UTC", "2024-03-29..2024-04-01"),
        ("year 0 thanksgiving", "UTC", "2024-11-28..2024-11-28"),
        ("year 0 cny", "UTC", "2024-02-10..2024-02-16"),
        ("early 2024", "UTC", "2024-01-01..2024-04-30"),
        ("around now", "UTC", "2024-02-26..2024-03-03"),
        ("2000s", "UTC", "2000-01-01..2009-12-31"),
        ("few week", "UTC", "2024-01-25..2024-02-15"),
        ("2024-02-31", "UTC", ""),
        ("..", "UTC", ""),
        ("now ;", "UTC", ""),
        ("none", "UTC", ""),
        ("week +10001", "UTC", ""),
    ] {
        let actual = resolve_code(code, anchor, zone)
            .into_iter()
            .map(|range| {
                let start = range.start.map_or_default(|date| date.to_string());
                let end = range.end.map_or_default(|date| date.to_string());
                format!("{start}..{end}")
            })
            .collect::<Vec<_>>()
            .join(";");
        assert_eq!(actual, expected, "{code} in {zone}");
    }
}

#[test]
fn invalid_date_weights_and_confidence_are_reported() {
    assert!(
        Text2Date::load(Path::new("Cargo.toml"), 0.5)
            .err()
            .unwrap()
            .to_string()
            .contains("safetensors")
    );
    assert!(
        Text2Date::load(Path::new("Cargo.toml"), f32::NAN)
            .err()
            .unwrap()
            .to_string()
            .contains("CONFIDENCE")
    );
}

#[tokio::test]
#[ignore = "requires the pinned model installed in the cache or specified by TEXT2DATE_WEIGHTS"]
async fn native_date_inference_smoke() {
    let parser = Text2Date::from_environment().await.unwrap();
    let today: Date = "2024-02-29".parse().unwrap();
    for (query, window) in [
        (
            "last week",
            Some(("2024-02-19T00:00:00", "2024-02-25T23:59:59.999999")),
        ),
        (
            "2025年3月3日の会議",
            Some(("2025-03-03T00:00:00", "2025-03-03T23:59:59.999999")),
        ),
        (
            "between 2020-01-01 and 2020-12-31",
            Some(("2020-01-01T00:00:00", "2020-12-31T23:59:59.999999")),
        ),
        ("before 2020", None),
        ("1mon ago", None),
        ("", None),
    ] {
        let expected = window.map(|(start, end)| TemporalWindow {
            start: start.parse().unwrap(),
            end: end.parse().unwrap(),
        });
        let actual = parser
            .analyze(query.into(), today, "UTC".into())
            .await
            .unwrap();
        assert_eq!(actual, expected, "{query}");
    }
    let before_date = "What happened before 2020?";
    let query = format!(
        "{before_date} {}. What happened yesterday?",
        "catalog ".repeat(40)
    );
    let ranges = parser.ranges(&query, today, "UTC");
    assert!(
        ranges
            .first()
            .is_some_and(|range| range.start.is_none() && range.end.is_some())
    );
    assert!(
        ranges
            .iter()
            .skip(1)
            .any(|range| range.start.is_some() && range.end.is_some())
    );
    assert_eq!(parser.analyze_sync(&query, today, "UTC"), None);
}

#[test]
#[ignore = "requires TEXT2DATE_WEIGHTS; run in release mode"]
fn pinned_python_query_analyzer_golden() {
    let path = std::env::var_os("TEXT2DATE_WEIGHTS").expect("set TEXT2DATE_WEIGHTS");
    let parser = Text2Date::load(Path::new(&path), 0.5).unwrap();
    let reference = std::env::var_os("HINDSIGHT_TEXT2DATE_GOLDEN").map_or_else(
        || include_bytes!("golden/date_windows.json").to_vec(),
        |path| std::fs::read(path).unwrap(),
    );
    let pairs: BTreeMap<String, Option<[DateTime; 2]>> =
        serde_json::from_slice(&reference).unwrap();
    assert_eq!(pairs.len(), 2538);
    let mut mismatches = Vec::new();
    for (case, expected) in &pairs {
        let (anchor, query) = case.split_once('\u{1f}').unwrap();
        let anchor: DateTime = anchor.parse().unwrap();
        let actual = parser.analyze_sync(query, anchor.date(), "UTC");
        let expected = expected.map(|[start, end]| TemporalWindow { start, end });
        if actual != expected {
            mismatches.push((anchor, query, actual, expected));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} / {} unmatched. First mismatches: {:#?}",
        mismatches.len(),
        pairs.len(),
        &mismatches[..mismatches.len().min(12)]
    );
    println!("{} / {} cases matched", pairs.len(), pairs.len());
}
