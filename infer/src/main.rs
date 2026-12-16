//! Inference service: POST /detect with a JPEG body -> JSON detections. A pool of ONNX Runtime
//! sessions (CUDA when available, CPU otherwise) serves concurrent streams.

mod yolo;

use std::{
    env,
    sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}},
    time::Instant,
};

use anyhow::Result;
use axum::{Json, Router, body::Bytes, extract::{Query, State}, http::StatusCode, routing::{get, post}};
use ort::{
    environment::Environment,
    ep,
    session::{Session, builder::{GraphOptimizationLevel, SessionBuilder}},
    value::TensorRef,
};
use serde::Deserialize;
use serde_json::{Value, json};

struct Pool {
    sessions: Vec<Mutex<Session>>,
    next: AtomicUsize,
    provider: String,
    input: String,
    output: String,
    size: u32,
    /// Optional model class -> served class (e.g. COCO 80 -> our 4); unmapped classes are dropped.
    class_map: Option<std::collections::HashMap<usize, usize>>,
}

#[derive(Deserialize)]
struct Params {
    conf: Option<f32>,
}

async fn detect(State(pool): State<Arc<Pool>>, Query(p): Query<Params>, body: Bytes) -> Result<Json<Value>, (StatusCode, String)> {
    let started = Instant::now();
    let pool2 = pool.clone();
    let conf = p.conf.unwrap_or(0.25);
    let res = tokio::task::spawn_blocking(move || -> Result<Value> {
        let img = image::load_from_memory(&body)?;
        let orig = (img.width(), img.height());
        let (input, lb) = yolo::preprocess(&img, pool2.size);
        let t_pre = started.elapsed().as_secs_f64() * 1000.0;
        let i = pool2.next.fetch_add(1, Ordering::Relaxed) % pool2.sessions.len();
        let mut session = pool2.sessions[i].lock().map_err(|_| anyhow::anyhow!("session poisoned"))?;
        let t0 = Instant::now();
        let outputs = session.run(ort::inputs![pool2.input.as_str() => TensorRef::from_array_view(&input)?])?;
        let t_model = t0.elapsed().as_secs_f64() * 1000.0;
        let arr = outputs[pool2.output.as_str()].try_extract_array::<f32>()?;
        let view = arr.view().into_dimensionality::<ndarray::Ix3>()?;
        let mut dets = yolo::postprocess(view.index_axis(ndarray::Axis(0), 0), &lb, conf, 0.45, orig);
        if let Some(map) = &pool2.class_map {
            dets = dets.into_iter().filter_map(|mut d| map.get(&d.class_id).map(|c| { d.class_id = *c; d })).collect();
        }
        Ok(json!({"detections": dets, "ms": {"pre": t_pre, "model": t_model, "total": started.elapsed().as_secs_f64() * 1000.0}}))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    res.map(Json).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))
}

/// Builder errors carry the builder (for recovery) and are not Send; keep only the message.
fn b<T>(r: std::result::Result<T, ort::Error<SessionBuilder>>) -> Result<T> {
    r.map_err(|e| anyhow::anyhow!("{e}"))
}

fn build(env: &Environment, model: &str, use_cuda: bool) -> Result<(Session, String)> {
    let mut builder = b(Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3))?;
    let mut provider = "cpu".to_string();
    if use_cuda {
        builder = b(builder.with_execution_providers([ep::CUDA::default().build().error_on_failure()]))?;
        provider = "cuda".into();
    }
    Ok((builder.commit_from_file(model)?, provider))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().init();
    let model = env::var("MODEL").unwrap_or_else(|_| "/models/street4.onnx".into());
    let n: usize = env::var("SESSIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let want_cuda = env::var("PROVIDER").map(|v| v != "cpu").unwrap_or(true);
    let env = ort::init().with_name("infer").build()?;
    let mut sessions = Vec::new();
    let mut provider = String::new();
    for _ in 0..n {
        // Fall back to CPU if CUDA cannot start (edge boxes without a GPU).
        let (s, p) = match build(&env, &model, want_cuda) {
            Ok(x) => x,
            Err(e) if want_cuda => {
                tracing::warn!("CUDA unavailable ({e}); using CPU");
                build(&env, &model, false)?
            }
            Err(e) => return Err(e),
        };
        provider = p;
        sessions.push(Mutex::new(s));
    }
    let (input, output) = {
        let s = sessions[0].lock().unwrap();
        (s.inputs()[0].name().to_string(), s.outputs()[0].name().to_string())
    };
    let class_map = env::var("CLASS_MAP").ok().filter(|v| !v.is_empty()).map(|v| {
        v.split(',').filter_map(|p| p.split_once(':')).filter_map(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?))).collect()
    });
    let pool = Arc::new(Pool { sessions, next: AtomicUsize::new(0), provider: provider.clone(), input, output, size: 640, class_map });
    let p2 = pool.clone();
    let app = Router::new()
        .route("/detect", post(detect))
        .route("/health", get(move || async move { Json(json!({"provider": p2.provider, "sessions": p2.sessions.len()})) }))
        .with_state(pool);
    let listener = tokio::net::TcpListener::bind("0.0.0.0:8090").await?;
    tracing::info!("infer listening on 8090 with {n} {provider} sessions");
    axum::serve(listener, app).await?;
    Ok(())
}
