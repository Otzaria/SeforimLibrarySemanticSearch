//! A segment's vectors as its IVF index holds them: the code at a position of a list,
//! scored against a query or decoded. Pure Rust: no FAISS call.
//!
//! An index built over rotated vectors holds `R·x` for each `x`, with `R` beside it in
//! `<id>.ivf.rot`; [`IvfVectors::index_query`] is the one place a query becomes `R·q`, and
//! [`IvfVectors::decode`] turns a code back with `Rᵀ`.

use super::layout::{CodeKind, IvfLayout, QueryScorer};
use crate::errors::VectorStoreError;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The rotation an index built with `--rotate` holds its vectors under, beside it:
/// `X.ivf.faiss` → `X.ivf.rot`.
pub fn rotation_path(index: &Path) -> PathBuf {
    let name = index
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = name.strip_suffix(".ivf.faiss").unwrap_or(&name);
    index.with_file_name(format!("{stem}.ivf.rot"))
}

const ROT_MAGIC: &[u8; 8] = b"OXVROT01";
/// Magic, `u32` d, `u32` nlist, `u64` CRC-32 of the index's centroid bytes.
const ROT_HEADER: usize = 24;
/// How far `R·Rᵀ` may stray from the identity: f32 rounding of an orthogonal matrix
/// stays orders of magnitude below it.
const ROT_TOLERANCE: f32 = 1e-3;

/// The `d × d` row-major `R` of `path`, checked against `layout`, and the CRC-32 of the
/// file: the index holds `R·x` for every vector `x`, so a query is searched as `R·q`. `R`
/// is orthogonal, so inner products, and with them the scores, are those of the unrotated
/// vectors.
pub(crate) fn read_rotation(
    path: &Path,
    layout: &IvfLayout,
) -> Result<(Box<[f32]>, u32), VectorStoreError> {
    let refuse = |why: String| VectorStoreError::OpenFailed {
        reason: format!("{}: {why}", path.display()),
    };
    let bytes = std::fs::read(path).map_err(|source| VectorStoreError::Unreadable {
        context: format!("reading {}", path.display()),
        source,
    })?;
    let d = layout.dim();
    if bytes.len() != ROT_HEADER + 4 * d * d || &bytes[..8] != ROT_MAGIC {
        return Err(refuse(format!("not a {d}-dimensional rotation")));
    }
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    let crc = u64::from_le_bytes(bytes[16..24].try_into().expect("eight bytes"));
    if word(8) as usize != d || word(12) as usize != layout.nlist() {
        return Err(refuse(format!(
            "a rotation of width {} for {} lists, the index has {d} and {}",
            word(8),
            word(12),
            layout.nlist()
        )));
    }
    let mut hasher = crc32fast::Hasher::new();
    for list in 0..layout.nlist() {
        hasher.update(layout.centroid_bytes(list));
    }
    let actual = u64::from(hasher.finalize());
    if crc != actual {
        return Err(refuse(format!(
            "made for centroids of CRC-32 {crc:08x}, the index's are {actual:08x}"
        )));
    }
    let matrix: Box<[f32]> = bytes[ROT_HEADER..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let off = (0..d)
        .flat_map(|i| (i..d).map(move |j| (i, j)))
        .map(|(i, j)| {
            let dot = dot(&matrix[i * d..(i + 1) * d], &matrix[j * d..(j + 1) * d]);
            (dot - if i == j { 1.0 } else { 0.0 }).abs()
        })
        .fold(0f32, f32::max);
    if off > ROT_TOLERANCE || !matrix.iter().all(|v| v.is_finite()) {
        return Err(refuse(format!(
            "not orthogonal: R·Rᵀ is {off} from the identity"
        )));
    }
    Ok((matrix, crc32fast::hash(&bytes)))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct IvfVectors {
    layout: IvfLayout,
    /// `R`, `dim × dim` row-major, when the index holds `R·x` for each vector `x`.
    rotation: Option<Box<[f32]>>,
    /// CRC-32 of the rotation file.
    rotation_crc32: Option<u32>,
}

impl std::fmt::Debug for IvfVectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IvfVectors")
            .field("layout", &self.layout)
            .field("rotated", &self.rotation.is_some())
            .finish()
    }
}

impl IvfVectors {
    /// The index at `index` and, when there is one beside it, its rotation.
    ///
    /// # Errors
    ///
    /// Whatever [`IvfLayout::open`] refuses, and a rotation of another index.
    pub fn open(index: &Path) -> Result<Self, VectorStoreError> {
        let layout = IvfLayout::open(index)?;
        let rotation_file = rotation_path(index);
        let rotated =
            rotation_file
                .try_exists()
                .map_err(|source| VectorStoreError::Unreadable {
                    context: format!("looking for {}", rotation_file.display()),
                    source,
                })?;
        let rotation = if rotated {
            Some(read_rotation(&rotation_file, &layout)?)
        } else {
            None
        };
        Ok(Self {
            layout,
            rotation_crc32: rotation.as_ref().map(|(_, crc)| *crc),
            rotation: rotation.map(|(matrix, _)| matrix),
        })
    }

    /// Whether the index holds its vectors rotated, and queries are rotated to match.
    pub fn rotated(&self) -> bool {
        self.rotation.is_some()
    }

    /// CRC-32 of the rotation file, when the index is rotated.
    pub fn rotation_crc32(&self) -> Option<u32> {
        self.rotation_crc32
    }

    pub fn layout(&self) -> &IvfLayout {
        &self.layout
    }

    /// How the index codes its vectors.
    pub fn kind(&self) -> CodeKind {
        self.layout.kind()
    }

    /// `query` as the index scores it — `R·query` under a rotation: every search and every
    /// code scored through the index takes its query from here, so the rotation is applied
    /// once, in this one place. A query of the wrong width is left for the scorer, or
    /// FAISS, to refuse.
    pub fn index_query<'q>(&self, query: &'q [f32]) -> Cow<'q, [f32]> {
        match &self.rotation {
            Some(matrix) if query.len() * query.len() == matrix.len() => Cow::Owned(
                matrix
                    .chunks_exact(query.len())
                    .map(|row| dot(row, query))
                    .collect(),
            ),
            _ => Cow::Borrowed(query),
        }
    }

    /// `query` prepared to score codes, already carried into the index's space.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::DimensionMismatch`] for a query not of the index's width.
    pub fn scorer(&self, query: &[f32]) -> Result<QueryScorer<'_>, VectorStoreError> {
        self.layout.scorer(&self.index_query(query))
    }

    /// The vector of the code at `offset` of `list` as the index decodes it — turned back
    /// by `Rᵀ` under a rotation — into `out`, which must be the index's width. Its product
    /// with a unit query is the score the scorer gives, to within rounding.
    ///
    /// # Panics
    ///
    /// When `out` is not [`IvfLayout::dim`] long, or the code is not in the index.
    pub fn decode(&self, list: usize, offset: usize, out: &mut [f32]) {
        let Some(matrix) = &self.rotation else {
            self.layout.decode(list, offset, out);
            return;
        };
        let mut rotated = vec![0f32; out.len()];
        self.layout.decode(list, offset, &mut rotated);
        let d = out.len();
        out.fill(0.0);
        for (row, y) in matrix.chunks_exact(d).zip(&rotated) {
            for (x, r) in out.iter_mut().zip(row) {
                *x += r * y;
            }
        }
    }
}
