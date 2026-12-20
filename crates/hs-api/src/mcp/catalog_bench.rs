use super::*;
use serde_json::json;
use std::{hint::black_box, time::Instant};

// Baseline alias dispatch from the original MCP catalog.
fn legacy_canonical(name: &str) -> &str {
    match name {
        "get_knowledge_base_tree" => "get_page_tree",
        "search_knowledge_base" => "search_pages",
        "get_knowledge_page" => "get_page",
        "create_knowledge_folder" => "create_page_folder",
        "create_knowledge_page" => "create_page",
        "update_knowledge_node" => "update_page_node",
        "delete_knowledge_node" => "delete_page_node",
        _ => name,
    }
}

#[test]
#[ignore = "release benchmark of MCP catalog construction, lookup, and policy"]
#[allow(clippy::too_many_lines)] // Compare initialization, validation, listing and lookup in one run.
fn benchmark_mcp_catalog() {
    let parse = || {
        serde_json::from_str::<Reference>(include_str!("../../../../docs/reference/mcp-tools.json"))
            .unwrap()
    };
    let compile = |tools: &[Tool]| {
        tools
            .iter()
            .map(|tool| jsonschema::validator_for(&json!(tool.input_schema)).unwrap())
            .collect::<Vec<_>>()
    };
    let start = Instant::now();
    for _ in 0..5 {
        let reference = parse();
        black_box((
            compile(&reference.multi),
            compile(&reference.single),
            compile(&reference.knowledge),
        ));
    }
    eprintln!("14 cold all 103 (5): {:?}", start.elapsed());
    let start = Instant::now();
    for _ in 0..5 {
        let reference = parse();
        let active = Catalog::new(&reference.multi);
        let active_tools = active
            .definitions
            .iter()
            .map(|def| def.tool.clone())
            .collect::<Vec<_>>();
        black_box(compile(&active_tools));
    }
    eprintln!("14 cold active eager (5): {:?}", start.elapsed());
    let start = Instant::now();
    for _ in 0..5 {
        let reference = parse();
        let catalog = Catalog::new(&reference.multi);
        black_box(catalog);
    }
    eprintln!("14 cold active lazy (5): {:?}", start.elapsed());
    let catalog = Catalog::new(&reference().multi);
    let recall = &catalog.definitions[catalog.index[ToolId::Recall as usize].unwrap()];
    let args = json!({"query":"test"}).as_object().unwrap().clone();
    let start = Instant::now();
    black_box(recall.arguments(args.clone()).unwrap());
    eprintln!("14 first recall validation: {:?}", start.elapsed());
    let start = Instant::now();
    for _ in 0..10_000 {
        black_box(recall.arguments(black_box(args.clone())).unwrap());
    }
    eprintln!(
        "14 warm 10k recall validations/defaults: {:?}",
        start.elapsed()
    );

    let instructions = Some("Use concise facts.");
    let all = ToolSet::from_names(None);
    let cached = listed_tools(Mode::Multi, instructions, all);
    let start = Instant::now();
    for _ in 0..10_000 {
        black_box(listed_tools(Mode::Multi, instructions, all));
    }
    let fresh = start.elapsed();
    let start = Instant::now();
    for _ in 0..10_000 {
        black_box(
            cached
                .iter()
                .map(|(_, tool)| tool.clone())
                .collect::<Vec<_>>(),
        );
    }
    eprintln!(
        "14 warm 10k descriptions: {fresh:?} -> {:?}",
        start.elapsed()
    );

    let names = catalog
        .definitions
        .iter()
        .map(|def| def.tool.name.to_string())
        .collect::<Vec<_>>();
    for count in [0, 1, 10, 38] {
        let names = (count != 0).then(|| &names[..count]);
        let legacy = |name: &str| {
            names.is_none_or(|names| {
                names
                    .iter()
                    .any(|candidate| legacy_canonical(candidate) == name)
            })
        };
        let policy = ToolSet::from_names(names);
        for definition in &catalog.definitions {
            assert_eq!(legacy(definition.id.name()), policy.contains(definition.id));
        }
        let start = Instant::now();
        for _ in 0..10_000 {
            for definition in &catalog.definitions {
                black_box(legacy(black_box(definition.id.name())));
            }
        }
        let linear = start.elapsed();
        let start = Instant::now();
        for _ in 0..10_000 {
            let policy = ToolSet::from_names(black_box(names));
            for definition in &catalog.definitions {
                black_box(policy.contains(black_box(definition.id)));
            }
        }
        eprintln!(
            "15 policy listing {count}, 10k: {linear:?} -> {:?}",
            start.elapsed()
        );
        let target = ToolId::UpdatePageNode;
        let start = Instant::now();
        for _ in 0..100_000 {
            black_box(
                catalog
                    .definitions
                    .iter()
                    .find(|def| def.tool.name == black_box(target.name()))
                    .filter(|_| legacy(target.name())),
            );
        }
        let linear = start.elapsed();
        let start = Instant::now();
        for _ in 0..100_000 {
            let policy = ToolSet::from_names(black_box(names));
            let target = ToolId::parse(canonical(black_box(target.name()))).unwrap();
            black_box(
                catalog.index[target as usize]
                    .filter(|_| policy.contains(target))
                    .map(|position| &catalog.definitions[position]),
            );
        }
        eprintln!(
            "15 policy call {count}, 100k: {linear:?} -> {:?}",
            start.elapsed()
        );
        let start = Instant::now();
        for _ in 0..100_000 {
            let target = ToolId::parse(canonical(black_box(target.name()))).unwrap();
            black_box(
                catalog.index[target as usize]
                    .filter(|_| ToolSet::allows(black_box(names), target))
                    .map(|position| &catalog.definitions[position]),
            );
        }
        eprintln!(
            "15 policy call {count}, indexed single check: {:?}",
            start.elapsed()
        );
    }
    let aliases = reference().aliases.keys().cloned().collect::<Vec<_>>();
    let start = Instant::now();
    for _ in 0..10_000 {
        for alias in &aliases {
            let name = legacy_canonical(black_box(alias));
            black_box(
                catalog
                    .definitions
                    .iter()
                    .find(|def| def.tool.name == name)
                    .filter(|_| aliases.iter().any(|alias| legacy_canonical(alias) == name)),
            );
        }
    }
    let legacy = start.elapsed();
    let start = Instant::now();
    for _ in 0..10_000 {
        for alias in &aliases {
            let id = ToolId::parse(canonical(black_box(alias))).unwrap();
            black_box(catalog.index[id as usize].filter(|_| ToolSet::allows(Some(&aliases), id)));
        }
    }
    eprintln!(
        "15 seven legacy aliases, 10k: {legacy:?} -> {:?}",
        start.elapsed()
    );
}

#[test]
#[ignore = "release benchmark of active-only decoding and static descriptions"]
fn benchmark_mcp_pass2_catalog() {
    for mode in [Mode::Multi, Mode::Single, Mode::Knowledge] {
        let old = || {
            let reference: Reference = serde_json::from_str(REFERENCE_JSON).unwrap();
            Catalog::new(match mode {
                Mode::Multi => &reference.multi,
                Mode::Single => &reference.single,
                Mode::Knowledge => &reference.knowledge,
            })
        };
        let active = active_catalog(mode, true);
        let previous = old();
        for (a, b) in previous.definitions.iter().zip(&active.definitions) {
            assert_eq!(
                serde_json::to_value(&a.tool).unwrap(),
                serde_json::to_value(&b.tool).unwrap()
            );
        }
        let measure = |f: &dyn Fn() -> Catalog| {
            let start = Instant::now();
            for _ in 0..100 {
                black_box(f());
            }
            start.elapsed()
        };
        let mut times = Vec::new();
        for f in [
            &old as &dyn Fn() -> Catalog,
            &|| active_catalog(mode, false),
            &|| active_catalog(mode, true),
        ] {
            let mut samples = Vec::new();
            for _ in 0..3 {
                samples.push(measure(f));
            }
            samples.sort();
            times.push(samples[1]);
        }
        eprintln!("pass2 13 {mode:?}, 100 full/active/borrowed: {times:?}");
        let list = |catalog: &Catalog| {
            catalog
                .definitions
                .iter()
                .map(|def| def.tool.clone())
                .collect::<Vec<_>>()
        };
        let borrowed = list(&active);
        let owned = list(&previous);
        assert_eq!(
            serde_json::to_value(&borrowed).unwrap(),
            serde_json::to_value(&owned).unwrap()
        );
        let copied_bytes: usize = owned
            .iter()
            .map(|tool| tool.name.len() + tool.description.as_ref().map_or(0, |d| d.len()))
            .sum();
        let measure_list = |tools: &[Tool]| {
            let start = Instant::now();
            for _ in 0..10_000 {
                black_box(tools.to_vec());
            }
            start.elapsed()
        };
        eprintln!(
            "pass2 14 {mode:?}, list 10k owned -> borrowed: {:?} -> {:?}, owned string bytes {copied_bytes}",
            measure_list(&owned),
            measure_list(&borrowed)
        );
    }
}

#[test]
#[ignore = "release benchmark of indexed MCP catalog construction"]
fn benchmark_mcp_pass3_indexed_catalog() {
    for mode in [Mode::Multi, Mode::Single, Mode::Knowledge] {
        let previous = active_catalog(mode, true);
        let current = indexed_catalog(mode);
        assert_eq!(previous.definitions.len(), current.definitions.len());
        for (old, new) in previous.definitions.iter().zip(&current.definitions) {
            assert_eq!(old.id, new.id);
            assert_eq!(
                serde_json::to_value(&old.tool).unwrap(),
                serde_json::to_value(&new.tool).unwrap()
            );
        }
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..5 {
            for indexed in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..100 {
                    black_box(if indexed {
                        indexed_catalog(mode)
                    } else {
                        active_catalog(mode, true)
                    });
                }
                times[usize::from(indexed)].push(start.elapsed());
            }
        }
        for sample in &mut times {
            sample.sort();
        }
        eprintln!(
            "pass3 10 {mode:?} 100 old -> indexed {:?} -> {:?}",
            times[0][2], times[1][2]
        );
    }
}

#[test]
fn common_validators_match_exact_diagnostics() {
    let multi = indexed_catalog(Mode::Multi);
    let single = indexed_catalog(Mode::Single);
    let mut shared = 0;
    for tool in &multi.definitions {
        if !tool.shared_input {
            continue;
        }
        shared += 1;
        let base = &single.definitions[single.index[tool.id as usize].unwrap()];
        for args in [
            json!({}),
            json!({"bank_id":"work"}),
            json!({"bank_id":null}),
            json!({"bank_id":17}),
            json!({"query":"test","bank_id":"work"}),
            json!({"unknown_property":true,"bank_id":"work"}),
            json!({"query":123,"bank_id":"work"}),
            json!({"limit":10,"bank_id":null}),
        ] {
            let args = args.as_object().unwrap();
            assert_eq!(
                tool.arguments_full(args.clone()),
                tool.arguments_using(args.clone(), Some(base)),
                "{:?}: {args:?}",
                tool.id
            );
        }
    }
    assert_eq!(shared, reference().single.len());
}

#[test]
#[ignore = "release benchmark of shared mode schema validation"]
fn benchmark_mcp_pass3_validators() {
    for (id, arguments) in [
        (
            ToolId::Recall,
            json!({"query":"query","bank_id":"work","tags":["one"]}),
        ),
        (ToolId::ListTags, json!({"limit":50})),
        (ToolId::ListTags, json!({"limit":50,"bank_id":"work"})),
    ] {
        let args = arguments.as_object().unwrap();
        let multi = indexed_catalog(Mode::Multi);
        let single = indexed_catalog(Mode::Single);
        let tool = &multi.definitions[multi.index[id as usize].unwrap()];
        let base = &single.definitions[single.index[id as usize].unwrap()];
        assert_eq!(
            tool.arguments_full(args.clone()),
            tool.arguments_using(args.clone(), Some(base))
        );
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..5 {
            for shared in [round % 2 == 0, round % 2 != 0] {
                let start = Instant::now();
                for _ in 0..20_000 {
                    black_box(
                        tool.arguments_using(black_box(args.clone()), shared.then_some(base))
                            .unwrap(),
                    );
                }
                times[usize::from(shared)].push(start.elapsed());
            }
        }
        for sample in &mut times {
            sample.sort();
        }
        eprintln!(
            "pass3 11 {id:?} bank {} warm 20k full -> shared {:?} -> {:?}",
            args.contains_key("bank_id"),
            times[0][2],
            times[1][2]
        );
        let mut cold = [Vec::new(), Vec::new()];
        for round in 0..7 {
            for shared in [round % 2 == 0, round % 2 != 0] {
                let multi = indexed_catalog(Mode::Multi);
                let single = indexed_catalog(Mode::Single);
                let tool = &multi.definitions[multi.index[id as usize].unwrap()];
                let base = &single.definitions[single.index[id as usize].unwrap()];
                let start = Instant::now();
                let mut single_args = args.clone();
                single_args.remove("bank_id");
                black_box(base.arguments_full(single_args).unwrap());
                black_box(
                    tool.arguments_using(args.clone(), shared.then_some(base))
                        .unwrap(),
                );
                cold[usize::from(shared)].push(start.elapsed());
            }
        }
        for sample in &mut cold {
            sample.sort();
        }
        eprintln!(
            "pass3 11 {id:?} cold both modes full -> shared {:?} -> {:?}",
            cold[0][3], cold[1][3]
        );
    }
}
