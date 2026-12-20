//! Release-mode comparison against the original Doc 13 detector.
use super::*;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
fn fingerprint(text: &str) -> String {
    let chars = text.chars().collect::<Vec<_>>();
    let count = chars.len();
    let keep = match count {
        0..=5 => return "[redacted]".into(),
        6..=15 => 2,
        _ => 4,
    };
    let mut result: String = chars[..keep].iter().collect();
    result.push_str("...");
    result.extend(chars[count - keep..].iter());
    result
}
fn luhn(value: &str) -> bool {
    let digits = value
        .chars()
        .filter(|ch| !matches!(ch, ' ' | '-'))
        .map(|ch| {
            let number = u32::from(ch);
            let index = DECIMAL_ZEROES
                .partition_point(|zero| *zero <= number)
                .checked_sub(1)?;
            let digit = number.checked_sub(DECIMAL_ZEROES[index])?;
            (digit < 10).then_some(digit)
        })
        .collect::<Option<Vec<_>>>();
    let Some(digits) = digits else {
        return false;
    };
    if digits.len() < 13 || digits.iter().all(|digit| *digit == digits[0]) {
        return false;
    }
    digits
        .iter()
        .rev()
        .enumerate()
        .map(|(index, digit)| {
            if index % 2 == 0 {
                *digit
            } else {
                (*digit * 2).div_euclid(10) + (*digit * 2).rem_euclid(10)
            }
        })
        .sum::<u32>()
        % 10
        == 0
}
fn hit(label: &str, value: &str) -> DefenseHit {
    DefenseHit {
        detector: label.into(),
        preview: fingerprint(value),
    }
}
fn redact_cards(content: &str, pattern: &Regex, hits: &mut Vec<DefenseHit>) -> Result<String> {
    static UUID: OnceLock<Regex> = OnceLock::new();
    let uuid = UUID.get_or_init(|| Regex::new(r"(?<![A-Za-z0-9_])[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}(?![A-Za-z0-9_])").expect("literal UUID regex"));
    let identifiers = uuid
        .find_iter(content)
        .map(|m| m.map(|m| m.range()).map_err(pattern_error))
        .collect::<Result<Vec<_>>>()?;
    let mut output = String::new();
    let mut copied = 0;
    let mut start = 0;
    while let Some(candidate) = pattern
        .find_from_pos(content, start)
        .map_err(pattern_error)?
    {
        let value = candidate.as_str();
        let index = identifiers.partition_point(|range| range.end <= candidate.start());
        let overlaps_uuid = identifiers
            .get(index)
            .is_some_and(|range| range.start < candidate.end());
        if !luhn(value) || overlaps_uuid {
            start = candidate.start() + value.chars().next().map_or(1, char::len_utf8);
            continue;
        }
        output.push_str(&content[copied..candidate.start()]);
        output.push_str("[REDACTED:credit_card]");
        hits.push(hit("credit_card", value));
        copied = candidate.end();
        start = copied;
    }
    output.push_str(&content[copied..]);
    Ok(output)
}
fn redact(initial: &str, exclude: &[String]) -> Result<(String, Vec<String>, Vec<DefenseHit>)> {
    let mut content = initial.to_owned();
    let mut matched = Vec::new();
    let mut hits = Vec::new();
    for (label, pattern) in patterns() {
        if exclude.iter().any(|skip| skip == label) {
            continue;
        }
        if *label == "credit_card" {
            let previous = hits.len();
            content = redact_cards(&content, pattern, &mut hits)?;
            if hits.len() != previous {
                matched.push((*label).into());
            }
            continue;
        }
        let mut output = String::new();
        let mut copied = 0;
        for captures in pattern.captures_iter(&content) {
            let captures = captures.map_err(pattern_error)?;
            let Some(full) = captures.get(0) else {
                continue;
            };
            let preview = if captures.len() == 1 {
                Some(full.as_str())
            } else {
                (1..captures.len())
                    .filter_map(|index| captures.get(index).map(|m| m.as_str()))
                    .filter(|text| !text.is_empty())
                    .reduce(|first, second| {
                        if second.chars().count() > first.chars().count() {
                            second
                        } else {
                            first
                        }
                    })
            };
            if let Some(value) = preview {
                hits.push(hit(label, value));
            }
            output.push_str(&content[copied..full.start()]);
            output.push_str("[REDACTED:");
            output.push_str(label);
            output.push(']');
            copied = full.end();
        }
        if copied > 0 {
            matched.push((*label).into());
            output.push_str(&content[copied..]);
            content = output;
        }
    }
    Ok((content, matched, hits))
}

#[test]
#[ignore = "release benchmark"]
fn doc13_pass1_benchmark_regex() {
    let clean = "An ordinary dated note about meeting and planning. 2026-12-20. ".repeat(300);
    let dense = format!(
        "{} 4111 1111 1111 1111 123-45-6789 {} ",
        "ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "postgresql://someone:fictional@localhost/db"
    )
    .repeat(40);
    let unicode =
        "４１１１ １１１１ １１１１ １１１１; 00000000-4111-1111-1111-111111111111; 1234 "
            .repeat(100);
    let cases = [(&clean, "clean"), (&dense, "dense"), (&unicode, "unicode")];
    for (text, label) in cases {
        let baseline = redact(text, &[]).unwrap();
        let candidate = super::redact(text, &[]).unwrap();
        assert_eq!(
            (
                candidate.0.as_deref().unwrap_or(text),
                candidate.1,
                candidate.2
            ),
            (baseline.0.as_str(), baseline.1, baseline.2)
        );
        let mut times = [Vec::<Duration>::new(), Vec::new()];
        for round in 0..7 {
            for candidate in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..15 {
                    if candidate {
                        black_box(super::redact(black_box(text), &[]).unwrap());
                    } else {
                        black_box(redact(black_box(text), &[]).unwrap());
                    }
                }
                times[usize::from(candidate)].push(start.elapsed() / 15);
            }
        }
        for samples in &mut times {
            samples.sort_unstable();
        }
        eprintln!(
            "doc13 pass1 13 {label} {} bytes: {:?} -> {:?}",
            text.len(),
            times[0][3],
            times[1][3]
        );
    }
}

#[test]
#[ignore = "release benchmark"]
fn doc13_pass2_benchmark_prepared_prefilter() {
    let clean = "An ordinary dated note about meeting and planning. 2026-12-20. ".repeat(300);
    let dense = format!(
        "{} 4111 1111 1111 1111 123-45-6789 {} ",
        "ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "postgresql://someone:fictional@localhost/db"
    )
    .repeat(40);
    let unicode =
        "４１１１ １１１１ １１１１ １１１１; 00000000-4111-1111-1111-111111111111; 1234 "
            .repeat(100);
    let exclusions = super::exclusions(&[]);
    for (label, input) in [("clean", clean), ("dense", dense), ("unicode", unicode)] {
        assert_eq!(
            super::redact_prepared(&input, &exclusions, false).unwrap(),
            super::redact_prepared(&input, &exclusions, true).unwrap()
        );
        let mut times = [vec![], vec![]];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..8 {
                    black_box(super::redact_prepared(black_box(&input), &exclusions, new).unwrap());
                }
                times[usize::from(new)].push(start.elapsed() / 8);
            }
        }
        for values in &mut times {
            values.sort_unstable();
        }
        eprintln!(
            "doc13 pass2 16 {label}, {} bytes: {:?} -> {:?}",
            input.len(),
            times[0][3],
            times[1][3]
        );
    }
}

#[tokio::test]
#[ignore = "release benchmark"]
async fn doc13_pass2_benchmark_batch_defense() {
    use super::{DefenseInput, MemoryDefense, RegexDefense};
    use hs_core::{RequestContext, defense::DefensePolicy};
    let defense = RegexDefense::new(std::sync::Arc::new(tokio::sync::Semaphore::new(1)));
    let ctx = RequestContext::default();
    let policy = DefensePolicy::parse(Some(&serde_json::json!({"enabled":true,"rules":[{"on":"sensitive_data","action":"redact","exclude":["aws_secret_key","openai_key"]}]}))).unwrap();
    let small = "An ordinary dated note about meeting and planning. ".repeat(12);
    for count in [8, 512] {
        let mut times = [vec![], vec![]];
        let mut ticks = [0usize; 2];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let counter = seen.clone();
                let tick = tokio::spawn(async move {
                    loop {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
                tokio::task::yield_now().await;
                let texts = vec![small.clone(); count];
                let start = Instant::now();
                if new {
                    let inputs = texts
                        .into_iter()
                        .map(|text| DefenseInput {
                            document_id: None,
                            text,
                            tags: &[],
                        })
                        .collect();
                    let results = defense.screen_batch(&policy, "bench", inputs, &ctx).await;
                    assert_eq!(results.len(), count);
                    assert!(
                        results
                            .into_iter()
                            .all(|result| result.unwrap().decision.action
                                == hs_core::defense::DefenseAction::Allow)
                    );
                } else {
                    for text in texts {
                        assert_eq!(
                            defense
                                .screen(&policy, "bench", None, &text, &[], &ctx)
                                .await
                                .unwrap()
                                .action,
                            hs_core::defense::DefenseAction::Allow
                        );
                    }
                }
                times[usize::from(new)].push(start.elapsed());
                ticks[usize::from(new)] += seen.load(std::sync::atomic::Ordering::Relaxed);
                tick.abort();
            }
        }
        for values in &mut times {
            values.sort_unstable();
        }
        eprintln!(
            "doc13 pass2 17 {count} short texts: {:?} -> {:?}; scheduler ticks {:?} across seven runs",
            times[0][3], times[1][3], ticks
        );
    }
}

#[test]
#[ignore = "release benchmark"]
fn doc13_pass3_benchmark_prefix_snapshot() {
    let clean = "An ordinary dated note about meeting and planning. 2026-12-20. ".repeat(180);
    let dense = format!(
        "{} {} 4111 1111 1111 1111 123-45-6789 {} {}",
        "ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "sk-AAAAAAAAAAAAAAAAAAAA",
        "postgresql://someone:fictional@localhost/db",
        "AKIAABCDEFGHIJKLMNOP"
    )
    .repeat(30);
    let unicode =
        "４１１１ １１１１ １１１１ １１１１; 00000000-4111-1111-1111-111111111111; 1234 "
            .repeat(80);
    let excluded = super::exclusions(&[]);
    for (label, input) in [("clean", clean), ("dense", dense), ("unicode", unicode)] {
        let previous = super::redact_with_prefilter(&input, &excluded, true, true).unwrap();
        assert_eq!(
            previous,
            super::redact_prepared(&input, &excluded, true).unwrap()
        );
        let mut times = [vec![], vec![]];
        for round in 0..7 {
            for new in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..8 {
                    black_box(
                        super::redact_with_prefilter(black_box(&input), &excluded, true, !new)
                            .unwrap(),
                    );
                }
                times[usize::from(new)].push(start.elapsed() / 8);
            }
        }
        for sample in &mut times {
            sample.sort_unstable();
        }
        eprintln!(
            "doc13 pass3 15 {label}, {} bytes: {:?} -> {:?}",
            input.len(),
            times[0][3],
            times[1][3]
        );
    }
}
