use super::*;
fn baseline_pack_search(
    bank: &str,
    candidates: &[KnowledgeCandidate],
    windows: &[(String, i32, String)],
    terms: &[String],
    max_tokens: usize,
    trace: bool,
    encoding: hs_core::tokens::Encoding,
) -> Value {
    let mut seen = HashSet::new();
    let mut results = Vec::new();
    let mut remaining = max_tokens;
    let mut hits = Vec::new();
    let mut steps = Vec::new();
    let mut keyword: Vec<_> = candidates
        .iter()
        .filter(|c| c.keyword_score > 0.0)
        .collect();
    keyword.sort_by(|a, b| b.keyword_score.total_cmp(&a.keyword_score));
    let arms = json!([{"name":"vector","results":candidates.iter().map(|c|json!({"document_id":c.document_id,"index":c.idx,"score":c.vector_score})).collect::<Vec<_>>()},{"name":"keyword","results":keyword.iter().map(|c|json!({"document_id":c.document_id,"index":c.idx,"score":c.keyword_score})).collect::<Vec<_>>()}]);
    for (rank, c) in candidates.iter().enumerate() {
        let mut result_rank = None;
        let outcome = if seen.contains(&(c.document_id.clone(), c.idx)) {
            "covered"
        } else {
            let mut parts = Vec::new();
            if c.media_type == "text" {
                for (_, idx, text) in windows
                    .iter()
                    .filter(|(id, idx, _)| id == &c.document_id && (*idx - c.idx).abs() <= 1)
                {
                    if seen.contains(&(c.document_id.clone(), *idx)) {
                        continue;
                    }
                    parts.push((*idx, text.as_str()));
                }
            }
            if parts.is_empty() {
                parts.push((c.idx, c.text.as_deref().unwrap_or_default()));
            }
            let window = parts
                .iter()
                .map(|(_, s)| *s)
                .collect::<Vec<_>>()
                .join("\n\n");
            let used = encoding
                .count(&window)
                .saturating_add(usize::from(c.media_type != "text") * 30);
            if used > remaining || remaining == 0 {
                "budget"
            } else {
                remaining -= used;
                for (idx, _) in parts {
                    seen.insert((c.document_id.clone(), idx));
                }
                let p = KnowledgePassage {
                    index: c.idx,
                    text: Some(window),
                    page: c.page,
                    start_ms: c.start_ms,
                    end_ms: c.end_ms,
                    media_key: c.media_key.clone(),
                };
                let mut value = passage_value(bank, &c.document_id, &c.media_type, &p);
                value["document_id"] = json!(c.document_id);
                value["filename"] = json!(c.filename);
                value["tags"] = json!(c.tags);
                value["document_url"] = json!(format!("{}/file", url(bank, &c.document_id)));
                results.push(value);
                result_rank = Some(results.len());
                steps.push(json!({"rank":rank+1,"action":"window","tokens":used,"total":max_tokens-remaining}));
                "returned"
            }
        };
        hits.push(json!({"rank":rank+1,"document_id":c.document_id,"index":c.idx,"score":c.vector_score+c.keyword_score,"keyword":c.keyword_score,"outcome":outcome,"result_rank":result_rank}));
    }
    let info=trace.then(||json!({"keyword_terms":terms,"candidate_searches":arms,"hits":hits,"budget_steps":steps,"tokens_used":max_tokens-remaining,"max_tokens":max_tokens}));
    json!({"results":results,"trace":info})
}

#[test]
#[ignore = "paired optimized-build benchmark"]
fn benchmark_knowledge_window_packing() {
    use std::time::{Duration, Instant};
    let encoding = hs_core::tokens::Encoding::default();
    let mut candidates = Vec::new();
    let mut windows = Vec::new();
    for i in 0..300 {
        let id = format!("manual-{:03}", i / 5);
        let idx = i % 5;
        let text = format!("Section {idx}. The blue pipeline rotates its deployment credentials.");
        windows.push((id.clone(), idx, text.clone()));
        candidates.push(KnowledgeCandidate {
            document_id: id,
            filename: Some("manual.md".into()),
            media_type: "text".into(),
            tags: vec!["safety".into()],
            idx,
            text: Some(text),
            page: None,
            start_ms: None,
            end_ms: None,
            media_key: None,
            vector_score: 0.42,
            keyword_score: 0.1,
            primary_score: 0.42,
            role_scores: std::collections::BTreeMap::new(),
            document_score: 0.42,
            ranking_score: 0.52,
            keyword_terms: std::collections::BTreeMap::new(),
        });
    }
    let terms = vec!["pipeline".into()];
    let expected = baseline_pack_search(
        "library",
        &candidates,
        &windows,
        &terms,
        100_000,
        false,
        encoding,
    );
    assert_eq!(
        pack_search("library", &candidates, &windows, 100_000, false, encoding),
        expected
    );
    let mut old = Vec::<Duration>::new();
    let mut new = Vec::<Duration>::new();
    for _ in 0..20 {
        let before = Instant::now();
        let value = baseline_pack_search(
            "library",
            &candidates,
            &windows,
            &terms,
            100_000,
            false,
            encoding,
        );
        old.push(before.elapsed());
        assert_eq!(value, expected);
        let before = Instant::now();
        let value = pack_search("library", &candidates, &windows, 100_000, false, encoding);
        new.push(before.elapsed());
        assert_eq!(value, expected);
    }
    old.sort();
    new.sort();
    eprintln!(
        "Doc15 window packing 300 hits: {:.3} -> {:.3} ms",
        old[old.len() / 2].as_secs_f64() * 1000.0,
        new[new.len() / 2].as_secs_f64() * 1000.0
    );
}

#[test]
fn budget_falls_back_to_a_single_passage_and_trace_explains_outcome() {
    let c = KnowledgeCandidate {
        document_id: "doc".into(),
        filename: None,
        media_type: "text".into(),
        tags: Vec::new(),
        idx: 1,
        text: Some("answer".into()),
        page: None,
        start_ms: None,
        end_ms: None,
        media_key: None,
        vector_score: 1.0,
        keyword_score: 0.0,
        primary_score: 1.,
        role_scores: std::collections::BTreeMap::new(),
        document_score: 1.,
        ranking_score: 1.,
        keyword_terms: std::collections::BTreeMap::new(),
    };
    let windows = vec![
        ("doc".into(), 0, "unrelated filler text".repeat(10)),
        ("doc".into(), 1, "answer".into()),
    ];
    let result = pack_search(
        "library",
        &[c],
        &windows,
        1,
        true,
        hs_core::tokens::Encoding::default(),
    );
    assert_eq!(result["results"][0]["text"], "answer");
    assert_eq!(result["trace"]["budget_steps"][0]["action"], "alone");
}
