//! bench <runner> <model.onnx> <ids.json> <out.json> [threads] [query_rounds]
//! runner: `ort` (dynamic: ORT_DYLIB_PATH; static: linked), `tract`, `candle`, or `none`.
//! `none` only proves the binary links, for the size of an engine without a runner.
use serde::Deserialize;
use std::time::Instant;

#[derive(Deserialize)]
struct Item {
    query: Vec<u32>,
    clauses: Vec<Vec<u32>>,
}
#[derive(Deserialize)]
struct Ids {
    queries: Vec<Vec<u32>>,
    items: Vec<Item>,
}

/// `[rows, len]` ids and mask, each row padded to the longest with masked-out zeros —
/// as the engine's `Worker::run` builds them.
fn batch(rows: &[&[u32]]) -> (usize, usize, Vec<i64>, Vec<i64>) {
    let len = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let mut ids = vec![0i64; rows.len() * len];
    let mut mask = vec![0i64; rows.len() * len];
    for (r, row) in rows.iter().enumerate() {
        for (i, &id) in row.iter().enumerate() {
            ids[r * len + i] = i64::from(id);
            mask[r * len + i] = 1;
        }
    }
    (rows.len(), len, ids, mask)
}

trait Runner {
    fn run(&mut self, rows: &[&[u32]]) -> Vec<Vec<f32>>;
}

#[cfg(any(feature = "dyn", feature = "static"))]
mod ort_runner {
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::Tensor;
    pub struct Ort(Session);
    impl Ort {
        pub fn open(model: &str, threads: usize) -> Ort {
            #[cfg(feature = "dyn")]
            let builder = ort::init_from(std::env::var("ORT_DYLIB_PATH").expect("ORT_DYLIB_PATH"))
                .expect("load runtime");
            #[cfg(not(feature = "dyn"))]
            let builder = ort::init();
            let env = builder.with_telemetry(false).build().expect("environment");
            // The engine's session options (`build_session_as_with_kernel_policy`).
            let session = Session::builder(&env)
                .unwrap()
                .with_optimization_level(GraphOptimizationLevel::All)
                .unwrap()
                .with_config_entry("session.x64quantprecision", "0")
                .unwrap()
                .with_intra_threads(threads)
                .unwrap()
                .with_intra_op_spinning(false)
                .unwrap()
                .with_parallel_execution(false)
                .unwrap()
                .with_inter_threads(1)
                .unwrap()
                .commit_from_file(model)
                .expect("session");
            eprintln!("runtime: {}", ort::info());
            Ort(session)
        }
    }
    impl super::Runner for Ort {
        fn run(&mut self, rows: &[&[u32]]) -> Vec<Vec<f32>> {
            let (n, len, ids, mask) = super::batch(rows);
            let out = self
                .0
                .run(ort::inputs![
                    "input_ids" => Tensor::from_array(([n, len], ids)).unwrap(),
                    "attention_mask" => Tensor::from_array(([n, len], mask)).unwrap(),
                ])
                .unwrap();
            let (_, data) = out["sentence_embedding"].try_extract_tensor::<f32>().unwrap();
            data.chunks(data.len() / n).map(<[f32]>::to_vec).collect()
        }
    }
}

#[cfg(feature = "tract")]
mod tract_runner {
    use tract_onnx::prelude::*;
    pub struct Tract(std::sync::Arc<TypedSimplePlan>);
    impl Tract {
        pub fn open(model: &str, _threads: usize) -> Tract {
            #[cfg(feature = "tract-mt")]
            if _threads > 1 {
                tract_linalg::multithread::set_default_executor(
                    tract_linalg::multithread::Executor::multithread(_threads),
                );
            }
            let model = tract_onnx::onnx()
                .model_for_path(model)
                .expect("tract: load")
                .into_optimized()
                .expect("tract: optimize")
                .into_runnable()
                .expect("tract: runnable");
            Tract(model)
        }
    }
    impl super::Runner for Tract {
        fn run(&mut self, rows: &[&[u32]]) -> Vec<Vec<f32>> {
            let (n, len, ids, mask) = super::batch(rows);
            let ids = tract_ndarray::Array2::from_shape_vec((n, len), ids).unwrap();
            let mask = tract_ndarray::Array2::from_shape_vec((n, len), mask).unwrap();
            let out = self
                .0
                .run(tvec!(Tensor::from(ids).into(), Tensor::from(mask).into()))
                .expect("tract: run");
            let v = out[0].to_plain_array_view::<f32>().unwrap();
            let data: Vec<f32> = v.iter().copied().collect();
            data.chunks(data.len() / n).map(<[f32]>::to_vec).collect()
        }
    }
}

#[cfg(feature = "candle")]
mod candle_runner {
    use candle_core::{Device, Tensor};
    use std::collections::HashMap;
    pub struct Candle(candle_onnx::onnx::ModelProto);
    impl Candle {
        pub fn open(model: &str) -> Candle {
            Candle(candle_onnx::read_file(model).expect("candle: load"))
        }
    }
    impl super::Runner for Candle {
        fn run(&mut self, rows: &[&[u32]]) -> Vec<Vec<f32>> {
            let (n, len, ids, mask) = super::batch(rows);
            let mut inputs = HashMap::new();
            inputs.insert("input_ids".to_string(), Tensor::from_vec(ids, (n, len), &Device::Cpu).unwrap());
            inputs.insert("attention_mask".to_string(), Tensor::from_vec(mask, (n, len), &Device::Cpu).unwrap());
            let out = candle_onnx::simple_eval(&self.0, inputs).expect("candle: run");
            out["sentence_embedding"].to_vec2::<f32>().unwrap()
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 * p).ceil() as usize).saturating_sub(1).min(sorted.len() - 1)]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kind, model, ids, out) = (&a[1], &a[2], &a[3], &a[4]);
    let threads: usize = a.get(5).map_or(1, |s| s.parse().unwrap());
    let rounds: usize = a.get(6).map_or(10, |s| s.parse().unwrap());
    let ids: Ids = serde_json::from_str(&std::fs::read_to_string(ids).unwrap()).unwrap();
    let t = Instant::now();
    let mut runner: Box<dyn Runner> = match kind.as_str() {
        #[cfg(any(feature = "dyn", feature = "static"))]
        "ort" => Box::new(ort_runner::Ort::open(model, threads)),
        #[cfg(feature = "tract")]
        "tract" => Box::new(tract_runner::Tract::open(model, threads)),
        #[cfg(feature = "candle")]
        "candle" => Box::new(candle_runner::Candle::open(model)),
        "none" => {
            println!("linked; no runner");
            return;
        }
        other => panic!("runner {other} not built in"),
    };
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    // Reference outputs: every query alone, every item's clauses as one padded batch.
    let query_vecs: Vec<Vec<f32>> = ids.queries.iter().map(|q| runner.run(&[q]).remove(0)).collect();
    let clause_vecs: Vec<Vec<Vec<f32>>> = ids
        .items
        .iter()
        .map(|it| runner.run(&it.clauses.iter().map(Vec::as_slice).collect::<Vec<_>>()))
        .collect();
    // Query latency: each query alone, `rounds` times over.
    let mut q = Vec::new();
    for _ in 0..rounds {
        for query in &ids.queries {
            let t = Instant::now();
            std::hint::black_box(runner.run(&[query]));
            q.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    q.sort_by(f64::total_cmp);
    // Highlight screen: per item, its query then its clauses in one padded run; 3 passes.
    let mut screens = Vec::new();
    let mut per_item = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        for it in &ids.items {
            let ti = Instant::now();
            std::hint::black_box(runner.run(&[&it.query]));
            std::hint::black_box(runner.run(&it.clauses.iter().map(Vec::as_slice).collect::<Vec<_>>()));
            per_item.push(ti.elapsed().as_secs_f64() * 1e3);
        }
        screens.push(t.elapsed().as_secs_f64() * 1e3);
    }
    per_item.sort_by(f64::total_cmp);
    screens.sort_by(f64::total_cmp);
    let report = serde_json::json!({
        "runner": kind, "threads": threads, "load_ms": load_ms,
        "query_p50_ms": percentile(&q, 0.5), "query_p95_ms": percentile(&q, 0.95), "query_runs": q.len(),
        "screen_ms_min": screens[0], "screen_ms_median": screens[1], "item_p50_ms": percentile(&per_item, 0.5),
        "query_vectors": query_vecs, "clause_vectors": clause_vecs,
    });
    std::fs::write(out, serde_json::to_string(&report).unwrap()).unwrap();
    println!(
        "{kind} threads={threads} load={load_ms:.0}ms query_p50={:.2}ms p95={:.2}ms screen={:.0}ms item_p50={:.2}ms",
        percentile(&q, 0.5), percentile(&q, 0.95), screens[0], percentile(&per_item, 0.5)
    );
}
