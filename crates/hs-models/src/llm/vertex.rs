use std::{fs, io::Read};

use hs_core::{Error, Result, config::LlmSlotConfig};
use rig_vertexai::VertexAi;

use super::{Completion, DynModel};

#[derive(Default)]
pub(super) struct VertexClients(Vec<(Target, VertexAi)>);

#[derive(PartialEq, Eq)]
struct Target {
    project: Option<String>,
    region: String,
    service_account_file: Option<String>,
}

impl VertexClients {
    pub(super) fn model(&mut self, config: &LlmSlotConfig) -> Result<DynModel<Completion>> {
        // D-047: Vertex Gemini uses Rig's prediction-service transport.
        if config.base_url.is_some() || config.default_headers.is_some() || config.api_key.is_some()
        {
            return Err(Error::BadRequest(
                "Vertex AI uses Google credentials and its regional endpoint. Clear the API key, base URL, and custom HTTP headers".into(),
            ));
        }
        let model = config.model.trim();
        let model = model.strip_prefix("google/").unwrap_or(model);
        if model.is_empty() || model.contains('/') {
            return Err(Error::BadRequest(
                "Vertex AI requires a Google model ID, optionally prefixed with google/".into(),
            ));
        }
        let target = Target {
            project: config
                .vertexai_project_id
                .clone()
                .or_else(|| std::env::var("GOOGLE_CLOUD_PROJECT").ok()),
            region: config
                .vertexai_region
                .as_deref()
                .unwrap_or("us-central1")
                .into(),
            service_account_file: config.vertexai_service_account_key.clone(),
        };
        Ok(self
            .get_or_build(target, connect)?
            .completion(model)
            .erase())
    }

    fn get_or_build(
        &mut self,
        target: Target,
        build: impl FnOnce(&Target) -> Result<VertexAi>,
    ) -> Result<VertexAi> {
        if let Some((_, client)) = self.0.iter().find(|(cached, _)| *cached == target) {
            return Ok(client.clone());
        }
        let client = build(&target)?;
        self.0.push((target, client.clone()));
        Ok(client)
    }
}

fn connect(target: &Target) -> Result<VertexAi> {
    let mut builder = VertexAi::builder().with_location(&target.region);
    if let Some(project) = &target.project {
        builder = builder.with_project(project);
    }
    if let Some(path) = &target.service_account_file {
        let invalid = || {
            Error::BadRequest("Could not load the configured Vertex AI service account file".into())
        };
        let file = fs::File::open(path).map_err(|_| invalid())?;
        let mut bytes = Vec::new();
        file.take(65_537)
            .read_to_end(&mut bytes)
            .map_err(|_| invalid())?;
        if bytes.len() > 65_536 {
            return Err(invalid());
        }
        let account = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
        let credentials = google_cloud_auth::credentials::service_account::Builder::new(account)
            .build()
            .map_err(|_| invalid())?;
        builder = builder.with_credentials(credentials);
    }
    // The Hindsight configuration path performs only local work here.
    // Rig's Google client connects when the model is first called.
    builder.build().map_err(|_| {
        Error::BadRequest(
            "Could not configure Vertex AI. Check the project and Google credentials".into(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use google_cloud_auth::credentials::anonymous;

    #[tokio::test]
    async fn reuses_clients_only_for_the_same_vertex_target() {
        let mut clients = VertexClients::default();
        let mut builds = 0;
        for (project, region, key) in [
            ("project-a", "us-central1", None),
            ("project-a", "us-central1", None),
            ("project-b", "us-central1", None),
            ("project-a", "europe-west1", None),
            ("project-a", "us-central1", Some("fixture-key.json")),
        ] {
            let target = Target {
                project: Some(project.into()),
                region: region.into(),
                service_account_file: key.map(str::to_owned),
            };
            let client = clients
                .get_or_build(target, |_| {
                    builds += 1;
                    Ok(VertexAi::builder()
                        .with_project(project)
                        .with_location(region)
                        .with_credentials(anonymous::Builder::new().build())
                        .build()
                        .unwrap())
                })
                .unwrap();
            assert_eq!(client.project(), project);
            assert_eq!(client.location(), region);
        }
        assert_eq!(builds, 4);
    }
}
