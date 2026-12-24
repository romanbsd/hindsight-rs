//! The Python tools/list snapshot is the wire contract for both argument modes.
#[cfg(test)]
use std::collections::BTreeMap;
use std::{borrow::Cow, sync::OnceLock};

use rmcp::model::{JsonObject, Tool};
#[cfg(test)]
use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Multi,
    Single,
    Knowledge,
}

// D-100: the remaining reference tools require curation and knowledge/session
// services. An ID is assigned only once the operation can be dispatched.
macro_rules! tool_ids {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub(super) enum ToolId { $($variant),+ }
        impl ToolId {
            #[cfg(test)]
            pub(super) const ALL: &[Self] = &[$(Self::$variant),+];
            pub(super) const COUNT: usize = [$(Self::$variant),+].len();
            pub fn parse(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$variant),)+ _ => None }
            }
            pub fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)+ }
            }
        }
    };
}
tool_ids! {
    CancelOperation => "cancel_operation",
    ClearMemories => "clear_memories",
    ClearMentalModel => "clear_mental_model",
    CreateBank => "create_bank",
    CreateDirective => "create_directive",
    CreateMentalModel => "create_mental_model",
    CreatePage => "create_page",
    CreatePageFolder => "create_page_folder",
    DeleteBank => "delete_bank",
    DeleteDirective => "delete_directive",
    DeleteDocument => "delete_document",
    DeleteMentalModel => "delete_mental_model",
    DeletePageNode => "delete_page_node",
    GetBank => "get_bank",
    GetBankStats => "get_bank_stats",
    GetDocument => "get_document",
    GetMemory => "get_memory",
    GetMentalModel => "get_mental_model",
    GetOperation => "get_operation",
    GetPage => "get_page",
    GetPageTree => "get_page_tree",
    ListBanks => "list_banks",
    ListDirectives => "list_directives",
    ListDocuments => "list_documents",
    ListMemories => "list_memories",
    ListMentalModels => "list_mental_models",
    ListOperations => "list_operations",
    ListTags => "list_tags",
    Recall => "recall",
    Reflect => "reflect",
    RefreshMentalModel => "refresh_mental_model",
    Retain => "retain",
    SearchMentalModels => "search_mental_models",
    SearchPages => "search_pages",
    SyncRetain => "sync_retain",
    UpdateBank => "update_bank",
    UpdateMemory => "update_memory",
    InvalidateMemory => "invalidate_memory",
    UpdateDocument => "update_document",
    UpdateMentalModel => "update_mental_model",
    UpdatePageNode => "update_page_node",
    CreateKnowledgeBank => "create_knowledge_bank",
    ListKnowledgeBanks => "list_knowledge_banks",
    GetKnowledgeBank => "get_knowledge_bank",
    DeleteKnowledgeBank => "delete_knowledge_bank",
    ListKnowledgeDocuments => "list_knowledge_documents",
    GetKnowledgeDocument => "get_knowledge_document",
    DeleteKnowledgeDocument => "delete_knowledge_document",
    IngestKnowledgeText => "ingest_knowledge_text",
    SearchKnowledgeBank => "search_knowledge_bank",
    ListKnowledgeTags => "list_knowledge_tags",
    ListSessions => "list_sessions",
    GetSession => "get_session",
    SearchSessions => "search_sessions",
}

impl ToolId {
    pub(super) fn read_only(self) -> bool {
        matches!(
            self,
            Self::ListSessions
                | Self::SearchSessions
                | Self::GetSession
                | Self::GetBank
                | Self::GetBankStats
                | Self::GetDocument
                | Self::GetPageTree
                | Self::GetPage
                | Self::GetMemory
                | Self::GetMentalModel
                | Self::GetOperation
                | Self::ListBanks
                | Self::ListDirectives
                | Self::ListDocuments
                | Self::ListMemories
                | Self::ListMentalModels
                | Self::SearchMentalModels
                | Self::ListOperations
                | Self::ListTags
                | Self::SearchPages
                | Self::ListKnowledgeBanks
                | Self::GetKnowledgeBank
                | Self::SearchKnowledgeBank
                | Self::ListKnowledgeDocuments
                | Self::GetKnowledgeDocument
                | Self::ListKnowledgeTags
                | Self::Recall
                | Self::Reflect
        )
    }

    pub(super) fn audited(self) -> bool {
        !self.read_only() || matches!(self, Self::Recall | Self::Reflect)
    }

    pub(super) fn is_knowledge(self) -> bool {
        matches!(
            self,
            Self::CreateKnowledgeBank
                | Self::ListKnowledgeBanks
                | Self::GetKnowledgeBank
                | Self::DeleteKnowledgeBank
                | Self::ListKnowledgeDocuments
                | Self::GetKnowledgeDocument
                | Self::DeleteKnowledgeDocument
                | Self::IngestKnowledgeText
                | Self::SearchKnowledgeBank
                | Self::ListKnowledgeTags
        )
    }
    pub(super) fn is_session(self) -> bool {
        matches!(
            self,
            Self::ListSessions | Self::GetSession | Self::SearchSessions
        )
    }
}
#[derive(Clone, Copy)]
pub(super) struct ToolSet(u64);
const _: () = assert!(ToolId::COUNT <= u64::BITS as usize);
impl ToolSet {
    pub fn from_names(names: Option<&[String]>) -> Self {
        Self(names.map_or(u64::MAX, |names| {
            names
                .iter()
                .filter_map(|name| ToolId::parse(canonical(name)))
                .fold(0, |mask, id| mask | (1 << id as u8))
        }))
    }
    /// Check one bank policy without building a complete mask.
    pub fn allows(names: Option<&[String]>, id: ToolId) -> bool {
        names.is_none_or(|names| {
            let target = id.name();
            names.iter().any(|name| canonical(name) == target)
        })
    }
    pub fn contains(self, id: ToolId) -> bool {
        self.0 & (1 << id as u8) != 0
    }
    pub fn write_names<'a>(
        self,
        ids: impl Iterator<Item = ToolId>,
        names: &'a mut [&'static str; ToolId::COUNT],
    ) -> &'a [&'static str] {
        let mut count = 0;
        for id in ids.filter(|id| self.contains(*id)) {
            names[count] = id.name();
            count += 1;
        }
        &names[..count]
    }
    pub(super) fn restrict_features(mut self, config: &hs_core::config::HindsightConfig) -> Self {
        for id in [
            ToolId::CreateKnowledgeBank,
            ToolId::ListKnowledgeBanks,
            ToolId::GetKnowledgeBank,
            ToolId::DeleteKnowledgeBank,
            ToolId::ListKnowledgeDocuments,
            ToolId::GetKnowledgeDocument,
            ToolId::DeleteKnowledgeDocument,
            ToolId::IngestKnowledgeText,
            ToolId::SearchKnowledgeBank,
            ToolId::ListKnowledgeTags,
            ToolId::ListSessions,
            ToolId::GetSession,
            ToolId::SearchSessions,
        ] {
            if (id.is_knowledge() && !config.enable_kb)
                || (id.is_session() && !config.enable_sessions)
            {
                self.0 &= !(1 << id as u8);
            }
        }
        self
    }
    pub fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct ValidatedArguments {
    pub body: JsonObject,
    pub bank_id: Option<String>,
}

pub(super) struct Definition {
    pub id: ToolId,
    pub tool: Tool,
    defaults: Vec<(String, Value)>,
    validator: OnceLock<jsonschema::Validator>,
    shared_input: bool,
}

impl Definition {
    fn new(id: ToolId, tool: Tool) -> Self {
        let defaults = tool
            .input_schema
            .get("properties")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(key, schema)| {
                schema
                    .get("default")
                    .filter(|value| !value.is_null())
                    .map(|value| (key.clone(), value.clone()))
            })
            .collect();
        Self {
            id,
            tool,
            defaults,
            validator: OnceLock::new(),
            shared_input: false,
        }
    }

    fn validator(&self) -> &jsonschema::Validator {
        self.validator.get_or_init(|| {
            jsonschema::validator_for(&Value::Object((*self.tool.input_schema).clone()))
                .expect("reference MCP input schema is valid")
        })
    }

    pub fn arguments(&self, args: JsonObject) -> Result<ValidatedArguments, String> {
        let base = self
            .shared_input
            .then(|| definition(Mode::Single, self.id))
            .flatten();
        self.arguments_using(args, base)
    }

    fn arguments_using(
        &self,
        mut args: JsonObject,
        base: Option<&Definition>,
    ) -> Result<ValidatedArguments, String> {
        // A generated equality check identifies common single/multi schemas.
        // On failure the exact mode validator owns the public diagnostic.
        if let Some(base) = base
            && args
                .get("bank_id")
                .is_none_or(|bank| bank.is_null() || bank.is_string())
        {
            let bank = args.remove_entry("bank_id");
            let value = Value::Object(args);
            let valid = base.validator().is_valid(&value);
            let Value::Object(mut values) = value else {
                unreachable!("constructed object")
            };
            if valid {
                return Ok(self.finish(values, bank.map(|(_, value)| value)));
            }
            if let Some((key, bank)) = bank {
                values.insert(key, bank);
            }
            args = values;
        }
        self.arguments_full(args)
    }

    fn arguments_full(&self, args: JsonObject) -> Result<ValidatedArguments, String> {
        let value = Value::Object(args);
        self.validator()
            .validate(&value)
            .map_err(|error| error.to_string())?;
        let Value::Object(args) = value else {
            unreachable!("constructed object")
        };
        Ok(self.finish(args, None))
    }

    fn finish(&self, mut args: JsonObject, bank: Option<Value>) -> ValidatedArguments {
        // Only signature defaults are filled. Nested trigger nulls remain explicit.
        for (key, default) in &self.defaults {
            if !args.contains_key(key) {
                args.insert(key.clone(), default.clone());
            }
        }
        let bank_id = bank
            .or_else(|| args.remove("bank_id"))
            .and_then(|value| match value {
                Value::String(bank) => Some(bank),
                _ => None,
            });
        args.retain(|_, value| !value.is_null());
        ValidatedArguments {
            body: args,
            bank_id,
        }
    }
}

#[cfg(test)]
#[derive(Deserialize)]
struct Reference {
    #[cfg(test)]
    aliases: BTreeMap<String, String>,
    multi: Vec<Tool>,
    single: Vec<Tool>,
    knowledge: Vec<Tool>,
}
#[cfg(test)]
fn reference() -> &'static Reference {
    static REFERENCE: OnceLock<Reference> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../docs/reference/mcp-tools.json"))
            .expect("reference MCP catalog is valid")
    })
}

struct Catalog {
    definitions: Vec<Definition>,
    index: [Option<usize>; ToolId::COUNT],
}

impl Catalog {
    fn from_definitions(definitions: Vec<Definition>) -> Self {
        let mut index = [None; ToolId::COUNT];
        for (position, definition) in definitions.iter().enumerate() {
            index[definition.id as usize] = Some(position);
        }
        Self { definitions, index }
    }
}

const REFERENCE_JSON: &str = include_str!("../../../../docs/reference/mcp-tools.json");

fn indexed_catalog(mode: Mode) -> Catalog {
    let definitions = super::catalog_index::entries(mode)
        .iter()
        .filter_map(|&(name, start, end, shared_input)| {
            let id = ToolId::parse(name)?;
            let mut tool: Tool = serde_json::from_str(&REFERENCE_JSON[start..end])
                .expect("generated reference MCP tool");
            tool.name = Cow::Borrowed(id.name());
            tool.description = super::descriptions::description(mode, id.name()).map(Cow::Borrowed);
            let mut definition = Definition::new(id, tool);
            definition.shared_input = shared_input;
            Some(definition)
        })
        .collect();
    Catalog::from_definitions(definitions)
}

fn catalog(mode: Mode) -> &'static Catalog {
    static MULTI: OnceLock<Catalog> = OnceLock::new();
    static SINGLE: OnceLock<Catalog> = OnceLock::new();
    static KNOWLEDGE: OnceLock<Catalog> = OnceLock::new();
    let cell = match mode {
        Mode::Multi => &MULTI,
        Mode::Single => &SINGLE,
        Mode::Knowledge => &KNOWLEDGE,
    };
    cell.get_or_init(|| indexed_catalog(mode))
}

pub(super) use super::aliases::canonical;

pub(super) fn tools(mode: Mode) -> impl Iterator<Item = &'static Definition> {
    catalog(mode).definitions.iter()
}

pub(super) fn definition(mode: Mode, id: ToolId) -> Option<&'static Definition> {
    let catalog = catalog(mode);
    catalog.index[id as usize].map(|position| &catalog.definitions[position])
}

pub(super) fn listed_tools(
    mode: Mode,
    instructions: Option<&str>,
    allowed: ToolSet,
) -> Vec<(ToolId, Tool)> {
    let instructions = instructions
        .map(str::trim)
        .filter(|value| !value.is_empty());
    tools(mode)
        .filter(|definition| allowed.contains(definition.id))
        .map(|definition| {
            let mut tool = definition.tool.clone();
            if matches!(definition.id, ToolId::Retain | ToolId::Recall)
                && let Some(instructions) = instructions
                && let Some(description) = &tool.description
            {
                tool.description = Some(
                    format!("{description}\n\nAdditional instructions: {instructions}").into(),
                );
            }
            (definition.id, tool)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reference_aliases_defaults_and_mode_index() {
        let reference = reference();
        assert_eq!(reference.aliases.len(), 7);
        for (alias, name) in &reference.aliases {
            let id = ToolId::parse(name).unwrap();
            assert_eq!(canonical(alias), name);
            assert!(ToolSet::from_names(Some(std::slice::from_ref(alias))).contains(id));
            assert!(ToolSet::allows(Some(std::slice::from_ref(alias)), id));
            assert_eq!(
                definition(Mode::Single, id).unwrap().tool.name,
                name.as_str()
            );
        }
        let recall = definition(Mode::Multi, ToolId::Recall).unwrap();
        let args = recall
            .arguments(json!({"query":"test"}).as_object().unwrap().clone())
            .unwrap();
        assert_eq!(args.body["budget"], "high");
        assert!(recall.arguments(JsonObject::new()).is_err());
        assert!(definition(Mode::Single, ToolId::ListBanks).is_none());
        assert!(definition(Mode::Knowledge, ToolId::Recall).is_none());
        for (mode, expected) in [
            (Mode::Multi, &reference.multi),
            (Mode::Single, &reference.single),
            (Mode::Knowledge, &reference.knowledge),
        ] {
            // The generated byte index must decode to the complete reference tools.
            assert_eq!(
                serde_json::to_value(
                    tools(mode)
                        .map(|definition| &definition.tool)
                        .collect::<Vec<_>>()
                )
                .unwrap(),
                serde_json::to_value(expected).unwrap(),
                "{mode:?} catalog differs from the reference",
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
    fn authorization_table_matches_the_http_and_mcp_operations() {
        use crate::contract::{OperationPolicy, POLICY_NAMES};

        let mut expected = std::collections::BTreeSet::new();
        for methods in crate::contract::reference()["paths"]
            .as_object()
            .unwrap()
            .values()
        {
            for (method, operation) in methods.as_object().unwrap() {
                let name = operation["operationId"].as_str().unwrap();
                assert!(expected.insert(name), "duplicate operation {name}");
                assert!(
                    method != "get" || !OperationPolicy::named(name).writes(),
                    "{name}"
                );
            }
        }
        // Knowledge tools authorize through their own bank checks, not this table.
        for id in ToolId::ALL.iter().filter(|id| !id.is_knowledge()) {
            expected.insert(id.name());
            assert_eq!(
                OperationPolicy::named(id.name()).writes(),
                !id.read_only(),
                "{id:?}"
            );
        }
        assert_eq!(
            POLICY_NAMES
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            expected
        );
    }
}
