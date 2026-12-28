//! Bounded diagnostics for possible indirect texture writes and recorded dual-stale uploads.

use super::{Copies, Reached};
use crate::encoder::Declared;
use crate::hazard::Access;
use crate::texture::{TextureInner, TextureObject};
use metal2vulkan::cache::Hash256;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

const LIMIT: usize = 16;
const TEXTURE_LIMIT: usize = 8;
static ENABLED: OnceLock<bool> = OnceLock::new();
static RENDER: AtomicUsize = AtomicUsize::new(0);
static COMPUTE: AtomicUsize = AtomicUsize::new(0);
static STALE_UPLOAD: AtomicUsize = AtomicUsize::new(0);

pub(crate) enum Pipeline {
    Render(Hash256),
    Compute(u64),
}

pub(crate) fn arm() {
    ENABLED.get_or_init(|| {
        let enabled =
            std::env::var_os("M2V_UNBOUND_TEXTURE_WRITE_DIAG").is_some_and(|value| value == "1");
        if enabled {
            let _ = writeln!(
                std::io::stderr().lock(),
                "m2v unbound-texture-write armed render={LIMIT} compute={LIMIT} stale_upload={LIMIT} textures_per_candidate={TEXTURE_LIMIT}"
            );
        }
        enabled
    });
}

pub(crate) fn enabled() -> bool {
    ENABLED.get() == Some(&true)
}

fn claim(hits: &AtomicUsize) -> Option<usize> {
    hits.try_update(Relaxed, Relaxed, |hits| (hits < LIMIT).then_some(hits + 1))
        .ok()
        .map(|hit| hit + 1)
}

/// The two interface flags admit a buffer write plus a storage image read, so these are
/// candidates. They neither identify a dynamic destination nor prove that a texture was written.
pub(crate) fn unbound_candidate<'a>(
    pipeline: Pipeline,
    reads_unbound: bool,
    declared: &[Declared],
    bound: impl Iterator<Item = &'a Arc<TextureInner>>,
    writes: impl Iterator<Item = (Reached<'a>, Access)>,
) {
    let hits = match &pipeline {
        Pipeline::Render(_) => &RENDER,
        Pipeline::Compute(_) => &COMPUTE,
    };
    let Some(hit) = claim(hits) else {
        return;
    };
    let (encoder, pipeline) = match pipeline {
        Pipeline::Render(digest) => ("render", crate::cache::hex(&digest)),
        Pipeline::Compute(content) => ("compute", content.to_string()),
    };

    let mut declared_texture_writes = 0;
    let mut declared_copied_writes = 0;
    for (_, access, texture, ..) in declared {
        if let (true, Some(texture)) = (access.writes(), texture.as_deref()) {
            declared_texture_writes += 1;
            declared_copied_writes += usize::from(texture.copied_shared());
        }
    }
    let mut accounted: HashSet<u32> = writes
        .filter_map(|(reached, access)| match (reached, access.writes()) {
            (
                Reached::Texture(texture) | Reached::Rows(texture) | Reached::Whole(texture),
                true,
            ) => Some(texture.id()),
            _ => None,
        })
        .collect();
    let mut uncovered = 0;
    let mut spans = String::new();
    for texture in bound {
        if !texture.copied_shared() || !accounted.insert(texture.id()) {
            continue;
        }
        uncovered += 1;
        if uncovered > TEXTURE_LIMIT {
            continue;
        }
        if let Some((_, copy)) = texture.copied_over() {
            let span = copy.memory;
            let _ = write!(
                &mut spans,
                " {}@{}:{:#x}..{:#x}/{:?}/storage_write={}",
                texture.id(),
                span.block.get(),
                span.start,
                span.end,
                copy.kind.pixel_format,
                texture.storage_gap(true, false).is_none(),
            );
        }
    }
    let _ = writeln!(
        std::io::stderr().lock(),
        "m2v unbound-texture-write candidate encoder={encoder} hit={hit} pipeline={pipeline} reads_unbound={reads_unbound} writes_unbound=true unbound_storage=true declared_texture_writes={declared_texture_writes} declared_copied_writes={declared_copied_writes} uncovered_bound_copied={uncovered} spans=[{spans}]"
    );
}

pub(super) fn watch_stale_uploads() -> bool {
    enabled() && STALE_UPLOAD.load(Relaxed) < LIMIT
}

/// After recording the full batch, an upload can only bypass its own copyback if none was
/// scheduled elsewhere in that batch.
pub(super) fn stale_uploads(copies: &Copies) {
    for &(texture, index) in &copies.stale_uploads {
        let upload = &copies.into[index];
        if copies.back.iter().any(|back| back.image == upload.image) {
            continue;
        }
        let Some(hit) = claim(&STALE_UPLOAD) else {
            break;
        };
        let span = upload.memory;
        let kind = upload.kind;
        let alias_back = copies.back.iter().any(|back| back.memory.meets(span));
        let _ = writeln!(
            std::io::stderr().lock(),
            concat!(
                "m2v unbound-texture-write stale-upload hit={} texture={} format={:?} size={}x{} ",
                "block={} span={:#x}..{:#x} cause={:?} exported={} imported={} alias_back={}"
            ),
            hit,
            texture,
            kind.pixel_format,
            kind.width,
            kind.height,
            span.block.get(),
            span.start,
            span.end,
            kind.cause,
            upload.exported,
            upload.imported,
            alias_back,
        );
    }
}
