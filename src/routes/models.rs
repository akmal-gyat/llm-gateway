use axum::Json;
use axum::extract::State;
use serde::Serialize;

use crate::AppState;

#[derive(Debug, Serialize)]
pub struct ModelsListResponse {
    pub object: &'static str,
    pub data: Vec<ModelItem>,
}

#[derive(Debug, Serialize)]
pub struct ModelItem {
    pub id: String,
    pub object: &'static str,
    pub owned_by: String,
}

/// `GET /v1/models` — lists configured model aliases.
pub async fn list_models(State(state): State<AppState>) -> Json<ModelsListResponse> {
    let mut data: Vec<ModelItem> = state
        .config
        .models
        .iter()
        .map(|(alias, cfg)| ModelItem {
            id: alias.clone(),
            object: "model",
            owned_by: cfg.provider.clone(),
        })
        .collect();
    data.sort_by(|a, b| a.id.cmp(&b.id));

    Json(ModelsListResponse {
        object: "list",
        data,
    })
}
