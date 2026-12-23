use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::response::Response;
use axum::Json;
use birdsong_store::{safe_clip_path, DetectionQuery, DetectionRecord, Order, Review};
use chrono::{TimeDelta, Utc};
use serde::Deserialize;
use serde::Serialize;
use serde_json::{json, Value};
use tower::ServiceExt;
use tower_http::services::ServeFile;

use super::error::{ApiError, ApiResult};
use super::params::{self, Params};
use super::AppState;

/// A page of results with cursors.
#[derive(Clone, Debug, Serialize)]
pub struct Page<T> {
    pub items: Vec<T>,
    /// Highest id on this page; pass as `after_id` (with `order=asc`) to get newer rows.
    /// `null` when the page is empty: keep using your previous cursor.
    pub next_after_id: Option<i64>,
    /// Lowest id on a full page; pass as `before_id` (with `order=desc`) to page back in time.
    /// `null` when the page was not full.
    pub next_before_id: Option<i64>,
}

fn page(items: Vec<DetectionRecord>, limit: u32) -> Page<DetectionRecord> {
    let next_after_id = items.iter().map(|r| r.id).max();
    let full = items.len() as u64 >= u64::from(limit);
    let next_before_id = if full {
        items.iter().map(|r| r.id).min()
    } else {
        None
    };
    Page {
        items,
        next_after_id,
        next_before_id,
    }
}

fn query_from(q: &Params) -> ApiResult<DetectionQuery> {
    Ok(DetectionQuery {
        after_id: params::opt_i64(q, "after_id")?,
        before_id: params::opt_i64(q, "before_id")?,
        since: params::opt_timestamp(q, "since")?,
        until: params::opt_timestamp(q, "until")?,
        species: params::text(q, "species"),
        min_confidence: params::opt_confidence(q, "min_confidence")?,
        kind: params::kind(q, None)?,
        limit: params::opt_limit(q)?,
        order: params::order(q)?,
    })
}

/// `GET /detections`
pub async fn list(
    State(state): State<AppState>,
    Query(q): Query<Params>,
) -> ApiResult<Json<Page<DetectionRecord>>> {
    let query = query_from(&q)?;
    let items = state.store.list(&query).await?;
    Ok(Json(page(items, query.effective_limit())))
}

/// `GET /detections/latest` (newest first, default 20).
pub async fn latest(
    State(state): State<AppState>,
    Query(q): Query<Params>,
) -> ApiResult<Json<Page<DetectionRecord>>> {
    let query = DetectionQuery {
        limit: Some(params::opt_limit(&q)?.unwrap_or(20)),
        kind: params::kind(&q, None)?,
        order: Order::Desc,
        ..Default::default()
    };
    let items = state.store.list(&query).await?;
    Ok(Json(page(items, query.effective_limit())))
}

async fn record(state: &AppState, raw_id: &str) -> ApiResult<DetectionRecord> {
    let id = params::id("detection id", raw_id)?;
    state
        .store
        .get(id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("detection {id} not found")))
}

/// `GET /detections/{id}`
pub async fn get_one(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<DetectionRecord>> {
    Ok(Json(record(&state, &id).await?))
}

#[derive(Clone, Copy)]
enum Asset {
    Audio,
    Spectrogram,
}

async fn serve_asset(
    state: AppState,
    raw_id: String,
    req: Request,
    asset: Asset,
) -> ApiResult<Response> {
    let rec = record(&state, &raw_id).await?;
    let (relative, what) = match asset {
        Asset::Audio => (rec.clip_path, "audio"),
        Asset::Spectrogram => (rec.spectrogram_path, "spectrogram"),
    };
    let missing = || {
        ApiError::not_found(format!(
            "no {what} for detection {} (never saved or already purged)",
            rec.id
        ))
    };
    let relative = relative.ok_or_else(missing)?;
    let path = safe_clip_path(&state.clips_dir, &relative).ok_or_else(missing)?;
    if !tokio::fs::try_exists(&path).await.unwrap_or(false) {
        return Err(missing());
    }
    let response = match ServeFile::new(&path).oneshot(req).await {
        Ok(response) => response,
        Err(never) => match never {},
    };
    Ok(response.map(Body::new))
}

/// `GET /detections/{id}/audio` (WAV, supports `Range`).
pub async fn audio(
    State(state): State<AppState>,
    Path(id): Path<String>,
    req: Request,
) -> ApiResult<Response> {
    serve_asset(state, id, req, Asset::Audio).await
}

/// `GET /detections/{id}/spectrogram.png`
pub async fn spectrogram(
    State(state): State<AppState>,
    Path(id): Path<String>,
    req: Request,
) -> ApiResult<Response> {
    serve_asset(state, id, req, Asset::Spectrogram).await
}

/// Body of `PUT /detections/{id}/review`: `{"verdict": "correct"}`, `"wrong"`, or `null` to clear.
#[derive(Deserialize)]
pub struct ReviewBody {
    verdict: Option<String>,
}

/// `PUT /detections/{id}/review`: record a person's verdict. Returns the updated detection.
///
/// Browsers on other sites cannot call this: CORS allows them only GET, HEAD and OPTIONS.
pub async fn review(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Result<Json<ReviewBody>, axum::extract::rejection::JsonRejection>,
) -> ApiResult<Json<DetectionRecord>> {
    let id = params::id("detection id", &id)?;
    let Json(body) = body.map_err(|e| ApiError::bad_request(format!("body: {e}")))?;
    let verdict = match body.verdict.as_deref() {
        None => None,
        Some(v) => Some(Review::parse(v).ok_or_else(|| {
            ApiError::bad_request(format!(
                "verdict must be \"correct\", \"wrong\" or null, got {v:?}"
            ))
        })?),
    };
    if !state.store.set_review(id, verdict).await? {
        return Err(ApiError::not_found(format!("detection {id} not found")));
    }
    record(&state, &id.to_string()).await.map(Json)
}

/// `GET /reviews`: per species, how many reviewed detections were correct, and the confidence
/// threshold that would have kept the wrong ones out.
pub async fn reviews(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let items = state.store.review_summary().await?;
    Ok(Json(json!({
        "target_precision": (f64::from(birdsong_store::TARGET_PRECISION) * 100.0).round() / 100.0,
        "min_reviews": birdsong_store::MIN_REVIEWS,
        "items": items,
    })))
}

/// Items in a review queue page when the request gives no `limit`.
const QUEUE_DEFAULT_LIMIT: u32 = 10;

/// `GET /reviews/queue?limit=`: detections worth checking by ear (rare or newly recorded species
/// nobody has confirmed yet), one per species, the most recently heard first. `total` counts the
/// whole queue; `items` holds the first `limit` of it.
pub async fn review_queue(
    State(state): State<AppState>,
    Query(q): Query<Params>,
) -> ApiResult<Json<Value>> {
    let limit = params::opt_limit(&q)?
        .unwrap_or(QUEUE_DEFAULT_LIMIT)
        .min(birdsong_store::MAX_LIMIT) as usize;
    let new_since = Utc::now() - TimeDelta::days(birdsong_store::NEW_SPECIES_DAYS);
    let queue = state
        .store
        .review_queue(birdsong_store::RARE_MAX_DETECTIONS, new_since)
        .await?;
    let total = queue.len();
    let items: Vec<Value> = queue
        .into_iter()
        .take(limit)
        .map(|c| {
            let info_url = state
                .species_links
                .get(&c.detection.scientific_name)
                .cloned();
            let mut item =
                serde_json::to_value(c).map_err(|e| ApiError::internal(e.to_string()))?;
            item["info_url"] = info_url.map_or(Value::Null, Value::String);
            Ok(item)
        })
        .collect::<ApiResult<_>>()?;
    Ok(Json(json!({
        "rare_max_detections": birdsong_store::RARE_MAX_DETECTIONS,
        "new_within_days": birdsong_store::NEW_SPECIES_DAYS,
        "total": total,
        "items": items,
    })))
}
