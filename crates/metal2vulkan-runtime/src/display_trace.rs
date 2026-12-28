//! Read-only tracing of three recently selected display textures and up to four of their direct
//! copied inputs. The consumer supplies its asynchronous timeline sink. The timeline alone
//! records no extra GPU work.

use crate::encoder::Declared;
use crate::hazard::Access;
use crate::over::{Reached, Span};
use crate::texture::{OverCopy, Texture, TextureInner, TextureObject};
use ash::vk::{self, Handle as _};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

const LIMIT: usize = 262_144;
const WINDOW_NS: u64 = 90_000_000_000;
type Sink = fn(&'static str, &[u64]);
type Work = [u64; 3];

static SINK: OnceLock<(Sink, u64)> = OnceLock::new();
static ENTRIES: Mutex<Entries> = Mutex::new(Entries {
    display: [None; 3],
    inputs: [None; 4],
});
static EVENTS: AtomicUsize = AtomicUsize::new(0);
static SELECTED: AtomicBool = AtomicBool::new(false);

struct Entries {
    display: [Option<Span>; 3],
    inputs: [Option<Span>; 4],
}

#[derive(Clone, Copy)]
pub(crate) struct DisplayParent {
    root: Span,
    image: u64,
}

enum Watched {
    Display(Span),
    Input,
}

fn recent<const N: usize>(entries: &mut [Option<Span>; N], span: Span) {
    let last = entries
        .iter()
        .position(|old| *old == Some(span))
        .unwrap_or(N - 1);
    entries[..=last].rotate_right(1);
    entries[0] = Some(span);
}

/// Installs a sink for a bounded, default-off diagnostic; it must not call the runtime or block on
/// I/O. Events stop after 90 seconds or 262,144 records, whichever is first.
pub fn start(sink: fn(&'static str, &[u64])) {
    if SINK
        .set((sink, crate::host_time().saturating_add(WINDOW_NS)))
        .is_ok()
    {
        sink("m2v_surface_trace_start", &[WINDOW_NS, LIMIT as u64]);
    }
}

/// No Metal counterpart. In an active display trace, enables an intrusive diagnostic with up to
/// four pixel captures of a statically bound input and a selected color attachment. `delay` is
/// measured from this call and must leave time in the existing trace window. The GPU copies
/// are recorded in the rendering's segment and the files in
/// `directory` are written after the command buffer completes. The diagnostic budgets 32 MiB per
/// capture and 64 MiB total. An available precise occlusion result is written to `draw.txt`.
/// `REIMS_DISPLAY_INPUT_CAPTURE_ROOTS_ONLY=1` limits inputs to selected display roots.
/// `REIMS_DISPLAY_INPUT_CAPTURE_INTERVAL_MS` sets the minimum interval in milliseconds. Zero
/// allows consecutive captures. Absent or invalid intervals use 3000 milliseconds.
/// Call once before encoding the work to capture.
pub fn start_input_capture(directory: PathBuf, delay: Duration) {
    if let Some(&(_, deadline)) = SINK.get() {
        crate::display_capture::start(directory, delay, deadline);
    }
}

/// Whether diagnostic work identification is armed, including before the first texture is selected.
pub fn armed() -> bool {
    SINK.get().is_some() && EVENTS.load(Relaxed) < LIMIT
}

pub(crate) fn active() -> bool {
    SELECTED.load(Relaxed) && armed()
}

/// Selects a texture over a copied buffer for the diagnostic's recent-target set, returning the
/// image handle, block number and pixel byte range. The diagnostic retains neither resource.
pub fn select(texture: &Texture) -> Option<[u64; 4]> {
    if !armed() {
        return None;
    }
    let (_, copy) = texture.copied_over()?;
    let span = copy.memory;
    let mut entries = ENTRIES.lock().ok()?;
    recent(&mut entries.display, span);
    SELECTED.store(true, Relaxed);
    Some([copy.image.as_raw(), span.block.get(), span.start, span.end])
}

/// Adds a consumer-side association to the same bounded timeline.
pub fn note(kind: &'static str, values: &[u64]) {
    let Some(&(sink, deadline)) = SINK.get() else {
        return;
    };
    if crate::host_time() >= deadline {
        if EVENTS.swap(LIMIT, Relaxed) < LIMIT {
            sink("m2v_surface_trace_stop", &[0]);
        }
        return;
    }
    if let Ok(previous) = EVENTS.try_update(Relaxed, Relaxed, |n| (n < LIMIT).then_some(n + 1)) {
        sink(kind, values);
        if previous + 1 == LIMIT {
            sink("m2v_surface_trace_stop", &[1]);
        }
    }
}

fn watched(span: Span) -> Option<Watched> {
    if !active() {
        return None;
    }
    let entries = ENTRIES.lock().ok()?;
    if let Some(root) = entries
        .display
        .iter()
        .flatten()
        .find(|root| root.meets(span))
    {
        return Some(Watched::Display(*root));
    }
    entries
        .inputs
        .iter()
        .flatten()
        .any(|input| input.meets(span))
        .then_some(Watched::Input)
}

/// Tests a statically bound, copied shader write against the display roots alone.
pub(crate) fn display_texture(texture: &Arc<TextureInner>) -> Option<DisplayParent> {
    let (_, copy) = texture.copied_over()?;
    display_parent(watched(copy.memory)?, copy.image.as_raw())
}

/// Tests the first actual byte of a blit's destination, rather than its whole bound buffer.
pub(crate) fn display_buffer_byte(span: Span, offset: u64) -> Option<DisplayParent> {
    let start = span.start.checked_add(offset)?;
    if start >= span.end {
        return None;
    }
    display_parent(
        watched(Span {
            start,
            end: start + 1,
            ..span
        })?,
        0,
    )
}

fn display_parent(watch: Watched, image: u64) -> Option<DisplayParent> {
    match watch {
        Watched::Display(root) => Some(DisplayParent { root, image }),
        Watched::Input => None,
    }
}

/// Values shared by resource events: queue, sequence, guest command object, Vulkan command
/// buffer, image, backing block number, and the backing byte interval.
/// Both layers can record an event, but only a display root can return a parent for discovery.
pub(crate) fn resource(
    kind: &'static str,
    work: Work,
    command: vk::CommandBuffer,
    reached: Reached<'_>,
    detail: &[u64],
) -> Option<DisplayParent> {
    if !active() {
        return None;
    }
    let (span, image) = match reached {
        Reached::Texture(texture) | Reached::Rows(texture) | Reached::Whole(texture) => {
            let (_, copy) = texture.copied_over()?;
            (copy.memory, copy.image.as_raw())
        }
        Reached::Buffer(span) => (span, 0),
    };
    event(kind, work, command, span, image, detail)
}

pub(crate) fn shader_writes<'a>(
    kind: &'static str,
    work: Work,
    command: vk::CommandBuffer,
    writes: impl IntoIterator<Item = (Reached<'a>, Access)>,
    pipeline: u64,
) -> Option<DisplayParent> {
    let mut parent = None;
    for (reached, access) in writes {
        if access.writes() {
            parent = parent.or(resource(kind, work, command, reached, &[pipeline]));
        }
    }
    parent
}

pub(crate) fn shader_inputs<'a>(
    kind: &'static str,
    work: Work,
    command: vk::CommandBuffer,
    static_reads: impl Iterator<Item = (u64, u64, &'a Arc<TextureInner>)>,
    declared: &[Declared],
    parent: Option<DisplayParent>,
) {
    let mut bound = HashSet::new();
    for (n, (stage, slot, texture)) in static_reads.enumerate() {
        bound.insert(Arc::as_ptr(texture));
        if n < 8 {
            input(kind, work, command, texture, [0, stage, slot], parent);
        }
    }
    for texture in declared
        .iter()
        .filter(|(_, access, ..)| access.reads())
        .filter_map(|(_, _, texture, ..)| texture.as_deref())
        .filter(|texture| !bound.contains(&Arc::as_ptr(texture)))
        .take(4)
    {
        input(kind, work, command, texture, [1, 0, 0], None);
    }
}

/// An input of an already identified operation. Unlike the destination, it need not be watched.
/// Its source class is 0 for a static stage/slot, 1 for a declaration and 2 for a blit operand.
pub(crate) fn input(
    kind: &'static str,
    work: Work,
    command: vk::CommandBuffer,
    texture: &Arc<TextureInner>,
    source: [u64; 3],
    parent: Option<DisplayParent>,
) {
    let image = if texture.texels() {
        0
    } else {
        texture.image().as_raw()
    };
    let d = texture.descriptor();
    let backing = texture.copied_over().map(|(_, copy)| copy.memory);
    let [block, start, end] =
        backing.map_or([0; 3], |span| [span.block.get(), span.start, span.end]);
    let values = [
        work[0],
        work[1],
        work[2],
        command.as_raw(),
        source[0],
        source[1],
        source[2],
        image,
        texture.id().into(),
        texture.format().as_raw() as u64,
        d.width.into(),
        d.height.into(),
        d.depth.into(),
        block,
        start,
        end,
    ];
    note(kind, &values);
    if let (Some(parent), Some(backing)) = (parent, backing) {
        discover_input(parent, backing, &values);
    }
}

fn discover_input(parent: DisplayParent, input: Span, values: &[u64; 16]) {
    if !armed() {
        return;
    }
    let Ok(mut entries) = ENTRIES.lock() else {
        return;
    };
    // Recheck the parent after recording the input. A selection on another thread can evict it.
    // Inputs that are already watched as displayed roots do not need a second LRU slot.
    if !entries.display.contains(&Some(parent.root))
        || entries
            .display
            .iter()
            .flatten()
            .any(|root| root.meets(input))
    {
        return;
    }
    if !entries.inputs.contains(&Some(input)) {
        let evicted = entries.inputs[entries.inputs.len() - 1];
        let mut discovery = [0; 23];
        discovery[..16].copy_from_slice(values);
        discovery[16..20].copy_from_slice(&[
            parent.image,
            parent.root.block.get(),
            parent.root.start,
            parent.root.end,
        ]);
        if let Some(span) = evicted {
            discovery[20..].copy_from_slice(&[span.block.get(), span.start, span.end]);
        }
        // Publish the association before making the input visible to other recording threads.
        note("m2v_surface_input_discovery", &discovery);
    }
    recent(&mut entries.inputs, input);
}

pub(crate) fn copy(
    kind: &'static str,
    command: vk::CommandBuffer,
    copy: &OverCopy,
    region: vk::BufferImageCopy,
    layout: vk::ImageLayout,
) {
    event(
        kind,
        [0; 3],
        command,
        copy.memory,
        copy.image.as_raw(),
        &[
            copy.buffer.as_raw(),
            region.buffer_offset,
            region.buffer_row_length.into(),
            region.buffer_image_height.into(),
            region.image_offset.x as u64,
            region.image_offset.y as u64,
            region.image_offset.z as u64,
            region.image_extent.width.into(),
            region.image_extent.height.into(),
            region.image_extent.depth.into(),
            layout.as_raw() as u64,
        ],
    );
}

pub(crate) fn copies_work(work: Work, command: vk::CommandBuffer, copies: &[OverCopy]) {
    if watches_copies(copies) {
        note(
            "m2v_surface_copy_work",
            &[work[0], work[1], work[2], command.as_raw()],
        );
    }
}

pub(crate) fn watches_copies(copies: &[OverCopy]) -> bool {
    copies.iter().any(|copy| watched(copy.memory).is_some())
}

fn event(
    kind: &'static str,
    work: Work,
    command: vk::CommandBuffer,
    span: Span,
    image: u64,
    detail: &[u64],
) -> Option<DisplayParent> {
    let watch = watched(span)?;
    let mut values = [0; 24];
    values[..8].copy_from_slice(&[
        work[0],
        work[1],
        work[2],
        command.as_raw(),
        image,
        span.block.get(),
        span.start,
        span.end,
    ]);
    let end = 8 + detail.len();
    values[8..end].copy_from_slice(detail);
    note(kind, &values[..end]);
    display_parent(watch, image)
}
