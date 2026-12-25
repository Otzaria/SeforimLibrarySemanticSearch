//! The lines nearest each of several points, ported from the engine the app uses today
//! (`semantic_nearest_in_set`). Lines are named by `(book.id, lineIndex)`, so its facets,
//! hydration and `stale_dropped` have nothing to do here.

use crate::engine::{book_keys, cancel_check, CancellationToken, Engine};
use crate::error::{Error, Result};
use crate::resolver::book_id_of;
use line_keys::directory::{ALIAS, NONE};
use otzaria_semantic_search::config::profiles::{DEFAULT_ALIAS_PENALTY, DEFAULT_WINDOW_PENALTY};
use otzaria_semantic_search::semantic::oxv::occurrence::ALIAS_WINDOW;
use otzaria_semantic_search::semantic::resolve::{ResolvedLine, VectorHit};
use otzaria_semantic_search::semantic::types::SearchFilters;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

/// Most points one [`Engine::nearest`] call starts from.
pub const MAX_NEAREST_POINTS: usize = 64;
/// Most vectors one point's scan returns.
pub const MAX_NEAREST_TOP_K: u32 = 2_000;
/// Most vectors [`NearestPool::Best`] pools before resolving them.
pub const MAX_NEAREST_CANDIDATES: u32 = 5_000;

/// A point a search starts from: a text, or a vector of the set's width. Exactly one of
/// `text` and `vector` is set.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NearestPoint {
    /// Embedded as a search embeds a query, unless `as_passage`.
    pub text: Option<String>,
    /// Embed `text` as a stored line is embedded, to compare a passage with passages.
    #[serde(default)]
    pub as_passage: bool,
    /// Scaled to unit length before the scan, so its scores are cosines like a text's.
    pub vector: Option<Vec<f32>>,
}

/// How the points' lines are returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NearestPool {
    /// One list: every line any point found, once, at its best score over the points.
    Best,
    /// One list per point, in the order the points were given.
    PerPoint,
}

/// Lines `from_line` to `to_line` of a book, both included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineSpan {
    /// The book's `book.id`.
    pub book_id: u64,
    /// The first line's `lineIndex`.
    pub from_line: u64,
    /// The last line's `lineIndex`.
    pub to_line: u64,
}

/// The lines nearest several points: see [`Engine::nearest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NearestRequest {
    /// 1 to [`MAX_NEAREST_POINTS`].
    pub points: Vec<NearestPoint>,
    /// How many vectors each point's scan returns, 1 to [`MAX_NEAREST_TOP_K`].
    pub top_k: u32,
    /// The books searched; `None` for all. An empty list is refused.
    pub books: Option<Vec<u64>>,
    /// Lines never returned, such as the passage the points were taken from.
    #[serde(default)]
    pub exclude: Vec<LineSpan>,
    /// Lines scoring under it are dropped.
    pub min_score: Option<f32>,
    /// How the points' lines are returned.
    pub pool: NearestPool,
    /// [`NearestPool::Best`] only: the most vectors pooled before they are resolved, 1 to
    /// [`MAX_NEAREST_CANDIDATES`]. The best-scored are kept.
    pub max_candidates: u32,
    /// [`NearestPool::Best`] only: score every line against every point.
    #[serde(default)]
    pub rescore: bool,
}

/// One line a point found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearestHit {
    /// The line's `book.id`.
    pub book_id: u64,
    /// The line's `lineIndex` in its book.
    pub line_index: u64,
    /// The window of the line whose vector matched; 0 is its first.
    pub window: u8,
    /// The line's similarity to the point that found it best, under the search's window and
    /// alias penalties.
    pub score: f32,
    /// Which point that is, by its index in [`NearestRequest::points`].
    pub point: u32,
    /// With `rescore`: the line's score for each point, under the same penalties; NaN where
    /// the set no longer holds the line's vector. Empty otherwise.
    pub point_scores: Vec<f32>,
}

/// What [`Engine::nearest`] found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearestResponse {
    /// [`NearestPool::Best`]: every line found, best first. Empty for `PerPoint`.
    pub hits: Vec<NearestHit>,
    /// [`NearestPool::PerPoint`]: one list per point, each best first. Empty for `Best`.
    pub per_point: Vec<Vec<NearestHit>>,
    /// The set generation searched.
    pub generation: u64,
    /// The library version that generation stands at.
    pub vectors_library_version: u32,
    /// Vectors found that no line of the admitted books holds.
    pub unresolved: u32,
    /// [`NearestPool::Best`] pooled more vectors than `max_candidates` and kept the best.
    pub truncated: bool,
    /// Time spent embedding the points' texts, in milliseconds.
    pub embed_ms: u64,
    /// Time spent scanning, in milliseconds.
    pub scan_ms: u64,
    /// Time spent tying vectors to lines, rescoring left out, in milliseconds.
    pub resolve_ms: u64,
    /// Time spent rescoring, in milliseconds.
    pub rescore_ms: u64,
}

fn ms(started: Instant) -> u64 {
    started.elapsed().as_millis() as u64
}

fn line_penalty(window: u8) -> f32 {
    match window {
        0 => 0.0,
        // A short line found through the neighbour whose vector it shares.
        ALIAS_WINDOW => DEFAULT_ALIAS_PENALTY,
        _ => DEFAULT_WINDOW_PENALTY,
    }
}

/// A line, the vector that found it, and the point that vector is best for.
struct Found {
    line: ResolvedLine,
    hit: usize,
    point: u32,
    score: f32,
}

struct Candidate {
    point: u32,
    hit: VectorHit,
    raw_scores: Vec<f32>,
}

impl Engine {
    /// The lines nearest each of `request.points`, in the open set.
    pub fn nearest(
        &self,
        request: &NearestRequest,
        cancel: &CancellationToken,
    ) -> Result<NearestResponse> {
        let invalid = |message: String| Error::Invalid(message);
        if request.points.is_empty() || request.points.len() > MAX_NEAREST_POINTS {
            return Err(invalid(format!(
                "nearest takes 1 to {MAX_NEAREST_POINTS} points, not {}",
                request.points.len()
            )));
        }
        if !(1..=MAX_NEAREST_TOP_K).contains(&request.top_k) {
            return Err(invalid(format!(
                "top_k is 1 to {MAX_NEAREST_TOP_K}, not {}",
                request.top_k
            )));
        }
        if request.pool == NearestPool::Best
            && !(1..=MAX_NEAREST_CANDIDATES).contains(&request.max_candidates)
        {
            return Err(invalid(format!(
                "max_candidates is 1 to {MAX_NEAREST_CANDIDATES}, not {}",
                request.max_candidates
            )));
        }
        let filters = match &request.books {
            Some(ids) if ids.is_empty() => {
                return Err(invalid("books cannot be empty".to_string()));
            }
            Some(ids) => {
                let mut keys = book_keys(ids)?;
                keys.sort_unstable();
                keys.dedup();
                Some(SearchFilters {
                    book_paths: Some(keys),
                    ..Default::default()
                })
            }
            None => None,
        };
        let info = self
            .coordinator
            .vector_set_info()
            .ok_or_else(|| Error::NotFound("no vector set is open".into()))?;
        let generation = info.generation;
        let changed =
            || Error::NotFound("the vector generation changed during nearest; try again".into());
        let resolver = self.resolver_at(generation)?;

        // The points' vectors: texts embedded by their role, vectors checked and scaled.
        let embed_started = Instant::now();
        let dim = info.identity.model.embedding_dim as usize;
        let mut vectors: Vec<Vec<f32>> = vec![Vec::new(); request.points.len()];
        let mut queries: (Vec<usize>, Vec<&str>) = (Vec::new(), Vec::new());
        let mut passages: (Vec<usize>, Vec<&str>) = (Vec::new(), Vec::new());
        for (index, point) in request.points.iter().enumerate() {
            match (&point.text, &point.vector) {
                (Some(text), None) => {
                    let role = if point.as_passage {
                        &mut passages
                    } else {
                        &mut queries
                    };
                    role.0.push(index);
                    role.1.push(text.as_str());
                }
                (None, Some(vector)) => {
                    if vector.len() != dim {
                        return Err(invalid(format!(
                            "point {index}: expected a {dim}-dimensional vector, got {}",
                            vector.len()
                        )));
                    }
                    let norm = vector
                        .iter()
                        .map(|&value| f64::from(value).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    if !norm.is_finite() || norm == 0.0 {
                        return Err(invalid(format!(
                            "point {index}: a vector must contain finite values with at least \
                             one nonzero value"
                        )));
                    }
                    vectors[index] = vector
                        .iter()
                        .map(|&value| (f64::from(value) / norm) as f32)
                        .collect();
                }
                _ => {
                    return Err(invalid(format!(
                        "point {index}: a point is a text or a vector, exactly one of them"
                    )))
                }
            }
        }
        for ((indices, texts), as_passage) in [(queries, false), (passages, true)] {
            if !texts.is_empty() {
                for (index, vector) in indices.iter().zip(self.embed(&texts, as_passage, cancel)?) {
                    vectors[*index] = vector;
                }
            }
        }
        let embed_ms = ms(embed_started);
        cancel_check(cancel)?;

        let scan_started = Instant::now();
        let views: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
        let books = resolver
            .admissible_books(filters.as_ref())
            .map_err(|e| Error::Update(format!("the key file could not be read: {e}")))?;
        let many = self.coordinator.vector_hits_many(
            &views,
            request.top_k as usize,
            books.as_ref(),
            DEFAULT_WINDOW_PENALTY,
            cancel,
        )?;
        if many.generation != generation {
            return Err(changed());
        }
        let scan_ms = ms(scan_started);

        let resolve_started = Instant::now();
        let unreadable = |e| Error::Update(format!("the key file could not be read: {e}"));
        let mut unresolved = 0u32;
        let mut exclusions: HashMap<u64, Vec<std::ops::RangeInclusive<u64>>> = HashMap::new();
        for span in &request.exclude {
            exclusions
                .entry(span.book_id)
                .or_default()
                .push(span.from_line..=span.to_line);
        }
        let mut found_of = |hits: &[VectorHit],
                            point: &dyn Fn(usize) -> u32,
                            lines: Vec<ResolvedLine>|
         -> Result<Vec<Found>> {
            let mut resolved = vec![false; hits.len()];
            let mut found = Vec::new();
            for line in lines {
                cancel_check(cancel)?;
                let index = line.hit as usize;
                let hit = &hits[index];
                resolved[index] = true;
                let score = hit.score + hit.applied_penalty - line_penalty(line.window);
                let excluded = book_id_of(&line.file_path)
                    .and_then(|id| exclusions.get(&id))
                    .is_some_and(|spans| spans.iter().any(|span| span.contains(&line.segment)));
                if !excluded && request.min_score.is_none_or(|least| score >= least) {
                    found.push(Found {
                        line,
                        hit: index,
                        point: point(index),
                        score,
                    });
                }
            }
            unresolved += resolved.iter().filter(|resolved| !**resolved).count() as u32;
            Ok(found)
        };
        let hits_of = |list: Vec<Found>, raw_scores: &[Vec<f32>]| -> Vec<NearestHit> {
            list.into_iter()
                .filter_map(|found| {
                    let penalty = line_penalty(found.line.window);
                    Some(NearestHit {
                        book_id: book_id_of(&found.line.file_path)?,
                        line_index: found.line.segment,
                        window: found.line.window,
                        score: found.score,
                        point: found.point,
                        point_scores: raw_scores
                            .get(found.hit)
                            .map_or_else(Vec::new, |s| s.iter().map(|raw| raw - penalty).collect()),
                    })
                })
                .collect()
        };
        let mut rescore_ms = 0;
        let mut truncated = false;
        let (hits, per_point) = match request.pool {
            NearestPool::Best => {
                // A keyed set's code is its key's within its index: an unfiltered scan names
                // no position.
                let mut best: HashMap<(u16, u64), Candidate> = HashMap::new();
                for (point, hits) in many.per_query.into_iter().enumerate() {
                    cancel_check(cancel)?;
                    for hit in hits {
                        let candidate = Candidate {
                            point: point as u32,
                            hit,
                            raw_scores: Vec::new(),
                        };
                        match best.entry((candidate.hit.seg, candidate.hit.key.column_value())) {
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                entry.insert(candidate);
                            }
                            std::collections::hash_map::Entry::Occupied(mut entry)
                                if candidate.hit.score > entry.get().hit.score =>
                            {
                                entry.insert(candidate);
                            }
                            _ => {}
                        }
                    }
                }
                let mut pool: Vec<Candidate> = best.into_values().collect();
                let limit = request.max_candidates as usize;
                truncated = pool.len() > limit;
                // A point that missed this vector's top-k can still score it best. Read the
                // matrix in batches to keep scratch space bounded.
                const SCORE_BATCH: usize = 4096;
                let directory = self
                    .directories
                    .cached(&self.vectors_dir.join(format!("gen-{generation:06}")))
                    .ok_or_else(|| Error::NotFound("no key directory is open".into()))?;
                // Each vector's score for each point: its code decoded, as the scan scores it.
                let score_rows = |batch: &[Candidate]| -> Result<Vec<Vec<Option<f32>>>> {
                    let mut rows = vec![Vec::with_capacity(batch.len()); views.len()];
                    for candidate in batch {
                        cancel_check(cancel)?;
                        let position = directory
                            .windows_of(candidate.hit.key.column_value())
                            .map(|ordinal| directory.codes()[ordinal as usize])
                            .find(|&code| code != NONE && code & ALIAS == 0);
                        let vector = match position {
                            Some(position) => {
                                self.coordinator.decode_position(position, generation)?
                            }
                            None => None,
                        };
                        for (row, view) in rows.iter_mut().zip(&views) {
                            row.push(vector.as_ref().map(|v| {
                                v.iter().zip(view.iter()).map(|(a, b)| a * b).sum::<f32>()
                            }));
                        }
                    }
                    if self.generation() != generation {
                        return Err(changed());
                    }
                    Ok(rows)
                };
                let mut score_pool = |pool: &mut [Candidate], keep_scores: bool| -> Result<()> {
                    let rescore_started = Instant::now();
                    for batch in pool.chunks_mut(SCORE_BATCH) {
                        let rows = score_rows(batch)?;
                        for (index, candidate) in batch.iter_mut().enumerate() {
                            let hit = &mut candidate.hit;
                            let original = candidate.point as usize;
                            let original_score = hit.score + hit.applied_penalty;
                            let mut best_raw = f32::NEG_INFINITY;
                            if keep_scores {
                                candidate.raw_scores.reserve_exact(rows.len());
                            }
                            for (point, row) in rows.iter().enumerate() {
                                let raw = row[index].unwrap_or(if point == original {
                                    original_score
                                } else {
                                    f32::NAN
                                });
                                if raw > best_raw {
                                    best_raw = raw;
                                    candidate.point = point as u32;
                                }
                                if keep_scores {
                                    candidate.raw_scores.push(raw);
                                }
                            }
                            hit.score = best_raw - hit.applied_penalty;
                        }
                    }
                    rescore_ms += ms(rescore_started);
                    Ok(())
                };
                if views.len() > 1 {
                    score_pool(&mut pool, request.rescore && !truncated)?;
                }
                let compare = |a: &Candidate, b: &Candidate| {
                    b.hit
                        .score
                        .total_cmp(&a.hit.score)
                        .then_with(|| (a.hit.seg, a.hit.key).cmp(&(b.hit.seg, b.hit.key)))
                };
                if truncated {
                    pool.select_nth_unstable_by(limit, compare);
                    pool.truncate(limit);
                }
                pool.sort_unstable_by(compare);
                if request.rescore {
                    if views.len() == 1 {
                        for candidate in &mut pool {
                            let hit = &candidate.hit;
                            candidate.raw_scores.push(hit.score + hit.applied_penalty);
                        }
                    } else if truncated {
                        score_pool(&mut pool, true)?;
                    }
                }
                let (hits, points): (Vec<_>, Vec<_>) = pool
                    .into_iter()
                    .map(|candidate| (candidate.hit, (candidate.point, candidate.raw_scores)))
                    .unzip();
                let (points, raw_scores): (Vec<_>, Vec<_>) = points.into_iter().unzip();
                let lines = resolver
                    .resolve(&hits, filters.as_ref(), cancel)
                    .map_err(unreadable)?;
                (
                    hits_of(found_of(&hits, &|index| points[index], lines)?, &raw_scores),
                    Vec::new(),
                )
            }
            NearestPool::PerPoint => {
                let mut per_point = Vec::with_capacity(many.per_query.len());
                for (point, hits) in many.per_query.into_iter().enumerate() {
                    let lines = resolver
                        .resolve(&hits, filters.as_ref(), cancel)
                        .map_err(unreadable)?;
                    per_point.push(hits_of(found_of(&hits, &|_| point as u32, lines)?, &[]));
                }
                (Vec::new(), per_point)
            }
        };
        cancel_check(cancel)?;
        let resolve_ms = ms(resolve_started).saturating_sub(rescore_ms);
        Ok(NearestResponse {
            hits,
            per_point,
            generation: many.generation,
            vectors_library_version: info.library_version,
            unresolved,
            truncated,
            embed_ms,
            scan_ms,
            resolve_ms,
            rescore_ms,
        })
    }
}
