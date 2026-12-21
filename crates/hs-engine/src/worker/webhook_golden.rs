use super::*;

#[derive(Deserialize)]
struct Fixture {
    secret: String,
    body_hex: String,
    timestamp: i64,
    legacy: String,
    versioned: String,
}

#[test]
fn webhook_signatures_match_python_golden() {
    let rows: Vec<Fixture> =
        serde_json::from_str(include_str!("../../tests/golden/webhook_signatures.json")).unwrap();
    for row in rows {
        let delivery = Delivery {
            url: "https://example.com".into(),
            secret: Some(row.secret),
            config: HttpConfig::default(),
            event: "retain.completed".into(),
            event_id: Some("fixture".into()),
            body: hex::decode(row.body_hex).unwrap(),
        };
        let headers = headers(&delivery, Uuid::nil(), row.timestamp).unwrap();
        assert_eq!(
            headers["x-hindsight-signature"].to_str().unwrap(),
            row.legacy
        );
        assert_eq!(headers["x-hub-signature-256"].to_str().unwrap(), row.legacy);
        assert_eq!(
            headers["x-hindsight-signature-v2"].to_str().unwrap(),
            row.versioned
        );
    }
}
