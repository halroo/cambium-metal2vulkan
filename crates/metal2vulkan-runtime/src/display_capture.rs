//! Opt-in pixel readback for the display trace. A pass contributes one read-only static input
//! and one stored color attachment shortly after recording its draw. The copies observe their
//! state at the end of rendering, before the ordinary copies back to the backing buffers.

use crate::coherence::{self, Point};
use crate::command::Building;
use crate::counters::Site;
use crate::device::Core;
use crate::display_trace;
use crate::pass::layout_barrier;
use crate::render::DrawPlace;
use crate::staging::Region;
use crate::texture::{OverCopy, TextureObject};
use crate::visibility::Query;
use ash::vk::{self, AccessFlags2 as Access, Handle as _, PipelineStageFlags2 as StageMask};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const PAIRS: u32 = 4;
const MAX_BYTES: u64 = 32 << 20;
const TOTAL_BYTES: u64 = 64 << 20;
const DEFAULT_INTERVAL_MS: u64 = 3_000;

struct Config {
    directory: PathBuf,
    start: u64,
    earliest: u64,
    deadline: u64,
    interval_ns: u64,
    roots_only: bool,
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static BUDGET: Mutex<Budget> = Mutex::new(Budget {
    taken: 0,
    bytes: 0,
    next: 0,
    recording: false,
});
static SKIPPED: AtomicU32 = AtomicU32::new(0);
static WATCHES: AtomicU32 = AtomicU32::new(0);
static DESCRIPTORS: Mutex<[Option<Watched>; PAIRS as usize]> = Mutex::new([None; PAIRS as usize]);

struct Budget {
    taken: u32,
    bytes: u64,
    next: u64,
    recording: bool,
}

impl Budget {
    fn ready(&self, config: &Config, now: u64) -> bool {
        !self.recording
            && self.taken < PAIRS
            && self.bytes < TOTAL_BYTES
            && (config.earliest.max(self.next)..config.deadline).contains(&now)
    }
}

/// An attempt takes its slot just before recording the draw. Hold it until recording the
/// copies or discarding the candidate, so another encoder cannot overtake either record point.
struct Reservation {
    index: u32,
    interval_ns: u64,
    copied: bool,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut budget = crate::device::lock(&BUDGET);
        budget.next = crate::host_time().saturating_add(self.interval_ns);
        budget.recording = false;
        drop(budget);
        if !self.copied {
            display_trace::note("m2v_display_capture_discarded", &[u64::from(self.index)]);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DescriptorKey {
    pub(crate) device: vk::Device,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) element: u32,
}

#[derive(Clone, Copy)]
struct Watched {
    key: DescriptorKey,
    command: vk::CommandBuffer,
    owner: u64,
}

pub(crate) fn watches_descriptors() -> bool {
    WATCHES.load(Relaxed) != 0 && display_trace::armed()
}

/// Installs the watch and its initial owner under the descriptor array's existing grants lock.
pub(crate) fn watch_descriptor(
    index: u32,
    key: DescriptorKey,
    command: vk::CommandBuffer,
    owner: u64,
) {
    let mut watched = crate::device::lock(&DESCRIPTORS);
    watched[index as usize] = Some(Watched {
        key,
        command,
        owner,
    });
    WATCHES.fetch_or(1 << index, Relaxed);
}

/// Called after the descriptor write, in the order guaranteed by the grants lock.
pub(crate) fn descriptor_changed(key: DescriptorKey, owner: u64, view: vk::ImageView) {
    let mut changed = false;
    {
        let mut watched = crate::device::lock(&DESCRIPTORS);
        for entry in watched
            .iter_mut()
            .flatten()
            .filter(|entry| entry.key == key)
        {
            entry.owner = owner;
            changed = true;
        }
    }
    if changed {
        display_trace::note(
            "m2v_display_descriptor_write",
            &[
                key.device.as_raw(),
                key.set.as_raw(),
                key.element.into(),
                owner,
                view.as_raw(),
            ],
        );
    }
}

/// Samples only the diagnostic's tracked owners before the Vulkan call, without locking grants.
pub(crate) fn submitting_descriptors(
    core: &Core,
    progress: u64,
    commands: impl Iterator<Item = vk::CommandBuffer>,
) {
    if !watches_descriptors() {
        return;
    }
    let mut submitted = [None; PAIRS as usize];
    {
        // No device lock or trace sink is called while this diagnostic lock is held.
        let mut watched = crate::device::lock(&DESCRIPTORS);
        for command in commands {
            for (index, entry) in watched.iter_mut().enumerate() {
                if let Some(entry) = entry {
                    if entry.command == command
                        && entry.key.device == core.device.handle()
                        && entry.key.set == core.arrays.set()
                    {
                        submitted[index] = Some(*entry);
                        // The Vulkan handle can be recycled before the completion callback.
                        entry.command = vk::CommandBuffer::null();
                    }
                }
            }
        }
    }
    for (index, entry) in submitted.into_iter().enumerate() {
        if let Some(entry) = entry {
            display_trace::note(
                "m2v_display_descriptor_submit",
                &[
                    entry.key.device.as_raw(),
                    entry.key.set.as_raw(),
                    entry.key.element.into(),
                    entry.owner,
                    entry.command.as_raw(),
                    progress,
                    index as u64,
                ],
            );
        }
    }
}

pub(crate) fn start(directory: PathBuf, delay: Duration, deadline: u64) {
    let start = crate::host_time();
    let earliest = start.saturating_add(u64::try_from(delay.as_nanos()).unwrap_or(u64::MAX));
    if earliest >= deadline {
        report("delay ends outside the display trace window");
        return;
    }
    CONFIG.get_or_init(|| {
        let roots_only = std::env::var_os("REIMS_DISPLAY_INPUT_CAPTURE_ROOTS_ONLY")
            .is_some_and(|value| value == "1");
        let interval_ns = std::env::var("REIMS_DISPLAY_INPUT_CAPTURE_INTERVAL_MS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(DEFAULT_INTERVAL_MS)
            .saturating_mul(1_000_000);
        display_trace::note(
            "m2v_display_capture_start",
            &[
                earliest,
                deadline,
                MAX_BYTES,
                u64::from(PAIRS),
                interval_ns,
                TOTAL_BYTES,
                u64::from(roots_only),
            ],
        );
        Config {
            directory,
            start,
            earliest,
            deadline,
            interval_ns,
            roots_only,
        }
    });
}

pub(crate) fn roots_only() -> bool {
    CONFIG.get().is_some_and(|config| config.roots_only)
}

pub(crate) fn ready() -> bool {
    CONFIG
        .get()
        .is_some_and(|config| crate::device::lock(&BUDGET).ready(config, crate::host_time()))
}

fn report(message: &str) {
    let _ = writeln!(io::stderr().lock(), "m2v display input capture: {message}");
}

fn skip(reason: u32, message: &str, bytes: u64) {
    let bit = 1 << reason;
    if SKIPPED.fetch_or(bit, Relaxed) & bit == 0 {
        display_trace::note("m2v_display_capture_skip", &[u64::from(reason), bytes]);
        report(message);
    }
}

/// A copied texture with the layout its image holds at the end of rendering.
pub(crate) struct Image {
    pub(crate) copy: OverCopy,
    id: u32,
    format: vk::Format,
    view_format: vk::Format,
}

impl Image {
    pub(crate) fn new(texture: &impl TextureObject) -> Option<Self> {
        let (_, copy) = texture.copied_over()?;
        if copy.aspects != vk::ImageAspectFlags::COLOR
            || copy.unit.block != [1, 1]
            || copy.unit.bytes == 0
        {
            skip(0, "unsupported image copy format", 0);
            return None;
        }
        Some(Self {
            copy,
            id: texture.id(),
            format: texture.image_format(),
            view_format: texture.format(),
        })
    }

    fn backing_bytes(&self) -> u64 {
        self.copy.range.1 - self.copy.range.0
    }

    fn describe(&self, text: &mut String, name: &str) {
        let copy = &self.copy;
        let extent = copy.region.image_extent;
        let texel = u64::from(copy.unit.bytes);
        let _ = writeln!(
            text,
            "{name} id={} image={} buffer={} block={} start={} end={} buffer_offset={} \
             vk_format={} vk_view_format={} width={} height={} depth={} texel_bytes={} \
             image_pitch={} backing_pitch={}",
            self.id,
            copy.image.as_raw(),
            copy.buffer.as_raw(),
            copy.memory.block.get(),
            copy.memory.start,
            copy.memory.end,
            copy.region.buffer_offset,
            self.format.as_raw(),
            self.view_format.as_raw(),
            extent.width,
            extent.height,
            extent.depth,
            texel,
            u64::from(extent.width) * texel,
            u64::from(copy.region.buffer_row_length) * texel,
        );
    }
}

pub(crate) struct Candidate {
    pub(crate) input: Image,
    pub(crate) target: Image,
    pub(crate) slot: u32,
    pub(crate) color: usize,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) binding: Binding,
    pub(crate) draw: String,
}

pub(crate) struct Binding {
    pub(crate) resource_id: u64,
    pub(crate) place: DrawPlace,
    pub(crate) ring_address: Option<u64>,
    pub(crate) push_recorded: bool,
    pub(crate) expected_index: u32,
    pub(crate) expected_owner: u64,
    pub(crate) expected_view: vk::ImageView,
}

#[derive(Clone, Copy)]
enum Samples {
    Precise(Query),
    Unavailable(&'static str),
}

/// A selected draw, with its budget reserved but its staging allocation deferred until the
/// encoder confirms that this was its only draw and the rendering has ended.
pub(crate) struct Pending {
    config: &'static Config,
    reservation: Reservation,
    candidate: Candidate,
    image: [Range<u64>; 2],
    backing: [Range<u64>; 2],
    samples: Samples,
    samples_at: u64,
}

/// Staging and metadata held until the command buffer's normal completion callback.
pub(crate) struct Capture {
    config: &'static Config,
    index: u32,
    work: [u64; 3],
    command: vk::CommandBuffer,
    candidate: Candidate,
    core: Arc<Core>,
    // A pair can exceed the staging ring's band limit and its command buffer need not
    // be committed yet. It owns a region until completion or abandonment.
    stage: Option<Region>,
    image: [Range<u64>; 2],
    backing: [Range<u64>; 2],
    samples: Samples,
    samples_at: u64,
    current_owner: Option<u64>,
    descriptor: DescriptorKey,
    retired: bool,
}

impl Candidate {
    /// Reserves a diagnostic just before recording its draw.
    pub(crate) fn reserve(self) -> Option<Box<Pending>> {
        let config = CONFIG.get()?;
        let images = [&self.input, &self.target];
        let bytes = images.iter().fold(0u64, |total, image| {
            total
                .saturating_add(image.copy.bytes)
                .saturating_add(image.backing_bytes())
        });
        if bytes > MAX_BYTES {
            skip(1, "pair exceeds the 32 MiB staging cap", bytes);
            return None;
        }
        let mut end = 0;
        let mut reserve = |size, align| {
            let offset = u64::next_multiple_of(end, align);
            end = offset + size;
            offset..end
        };
        let image =
            images.map(|image| reserve(image.copy.bytes, 4 * u64::from(image.copy.unit.bytes)));
        let backing = images.map(|image| reserve(image.backing_bytes(), 4));
        let samples_at = reserve(8, 8).start;
        if end > MAX_BYTES {
            skip(1, "pair exceeds the 32 MiB staging cap", end);
            return None;
        }
        let reservation = {
            let mut budget = crate::device::lock(&BUDGET);
            if !budget.ready(config, crate::host_time()) {
                return None;
            }
            if budget.bytes + end > TOTAL_BYTES {
                drop(budget);
                skip(2, "pair exceeds the remaining staging budget", end);
                return None;
            }
            let reservation = Reservation {
                index: budget.taken,
                interval_ns: config.interval_ns,
                copied: false,
            };
            budget.taken += 1;
            budget.bytes += end;
            budget.recording = true;
            reservation
        };
        Some(Box::new(Pending {
            config,
            reservation,
            candidate: self,
            image,
            backing,
            samples: Samples::Unavailable("not_recorded"),
            samples_at,
        }))
    }
}

impl Pending {
    /// Lends the draw a new, host-reset query from the same pools as guest visibility results.
    pub(crate) fn query(
        &mut self,
        building: &mut Building,
        guest_active: bool,
        split_draw: bool,
    ) -> Option<Query> {
        self.samples = if guest_active {
            Samples::Unavailable("guest_query")
        } else if split_draw {
            Samples::Unavailable("multiple_native_draws")
        } else {
            match building.take_query() {
                Ok(query) => Samples::Precise(query),
                Err(error) => {
                    report(&format!(
                        "precise occlusion query allocation failed ({error})"
                    ));
                    Samples::Unavailable("allocation_failed")
                }
            }
        };
        match self.samples {
            Samples::Precise(query) => Some(query),
            Samples::Unavailable(_) => None,
        }
    }

    pub(crate) fn pushed(&mut self, push_recorded: bool) {
        self.candidate.binding.push_recorded = push_recorded;
    }

    /// Records the readbacks; the caller keeps both textures until command buffer retirement.
    ///
    /// # Safety
    /// `command` records outside rendering, the images have their stated layouts, and any
    /// query assigned to this draw has ended in `command`.
    pub(crate) unsafe fn record(
        self,
        core: &Arc<Core>,
        work: [u64; 3],
        command: vk::CommandBuffer,
    ) -> Option<Capture> {
        let Self {
            config,
            mut reservation,
            candidate,
            image,
            backing,
            samples,
            samples_at,
        } = self;
        let index = reservation.index;
        if crate::host_time() >= config.deadline {
            return None;
        }
        let end = samples_at + 8;
        let stage = match Region::new(core, end, Site::StagingRegion) {
            Ok(stage) => stage,
            Err(error) => {
                report(&format!("pair {index} staging allocation failed ({error})"));
                return None;
            }
        };
        let descriptor = DescriptorKey {
            device: core.device.handle(),
            set: core.arrays.set(),
            element: candidate.binding.resource_id as u32,
        };
        let current_owner = core
            .arrays
            .watch_sampled_descriptor(index, descriptor, command);
        let capture = Capture {
            config,
            index,
            work,
            command,
            candidate,
            core: Arc::clone(core),
            stage: Some(stage),
            image,
            backing,
            samples,
            samples_at,
            current_owner,
            descriptor,
            retired: false,
        };
        // SAFETY: the caller's contract, and this capture owns the destination buffer.
        unsafe { capture.copy(&core.device, end) };
        display_trace::note("m2v_display_capture_recorded", &capture.trace_values());
        reservation.copied = true;
        drop(reservation);
        Some(capture)
    }
}

impl Capture {
    fn stage(&self) -> &Region {
        self.stage.as_ref().expect("only drop takes the region")
    }

    fn trace_values(&self) -> [u64; 8] {
        let [queue, sequence, object] = self.work;
        [
            queue,
            sequence,
            object,
            self.command.as_raw(),
            u64::from(self.index),
            self.candidate.input.copy.image.as_raw(),
            self.candidate.target.copy.image.as_raw(),
            u64::from(self.candidate.slot),
        ]
    }

    /// # Safety
    /// The images are in their stated layouts and the enclosing segment is recording outside
    /// rendering. It retains these resources until normal completion.
    unsafe fn copy(&self, device: &ash::Device, len: u64) {
        let images = [&self.candidate.input.copy, &self.candidate.target.copy];
        let transfer = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let range = |copy: &OverCopy| {
            vk::ImageSubresourceRange::default()
                .aspect_mask(copy.aspects)
                .level_count(1)
                .layer_count(1)
        };
        let away = images.map(|copy| {
            layout_barrier(copy.image, range(copy), copy.home, transfer)
                .dst_stage_mask(StageMask::COPY)
                .dst_access_mask(Access::TRANSFER_READ)
        });
        let buffer_barrier = |buffer, offset, size| {
            vk::BufferMemoryBarrier2::default()
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .offset(offset)
                .size(size)
        };
        let ready = images.map(|copy| {
            buffer_barrier(
                copy.buffer,
                copy.region.buffer_offset,
                copy.range.1 - copy.range.0,
            )
            .src_stage_mask(StageMask::ALL_COMMANDS)
            .src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(StageMask::COPY)
            .dst_access_mask(Access::TRANSFER_READ)
        });
        let home = images.map(|copy| {
            layout_barrier(copy.image, range(copy), transfer, copy.home)
                .src_stage_mask(StageMask::COPY)
                .src_access_mask(Access::TRANSFER_READ)
        });
        let stage = self.stage().buffer;
        let host = [buffer_barrier(stage, 0, len)
            .src_stage_mask(StageMask::ALL_TRANSFER)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(StageMask::HOST)
            .dst_access_mask(Access::HOST_READ)];
        // SAFETY: each copied subresource and backing range was checked when created; fields
        // changed here put each read into a separate aligned range of the staging buffer.
        unsafe {
            device.cmd_pipeline_barrier2(
                self.command,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&away)
                    .buffer_memory_barriers(&ready),
            );
            for (at, copy) in images.into_iter().enumerate() {
                let region = vk::BufferImageCopy {
                    buffer_offset: self.image[at].start,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    ..copy.region
                };
                device.cmd_copy_image_to_buffer(
                    self.command,
                    copy.image,
                    transfer,
                    stage,
                    &[region],
                );
                let backing = &self.backing[at];
                let region = vk::BufferCopy::default()
                    .src_offset(copy.region.buffer_offset)
                    .dst_offset(backing.start)
                    .size(backing.end - backing.start);
                device.cmd_copy_buffer(self.command, copy.buffer, stage, &[region]);
            }
            if let Samples::Precise(query) = self.samples {
                query.copy(device, self.command, 1, (stage, self.samples_at));
            }
            device.cmd_pipeline_barrier2(
                self.command,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&home)
                    .buffer_memory_barriers(&host),
            );
        }
    }

    /// Reads only staging the ordinary progress wait has made available to the host.
    pub(crate) fn retire(mut self) {
        self.retired = true;
        let core = &self.core;
        if let Some(coherence) = &core.coherence {
            let stage = self.stage();
            let written = coherence::Range::widened(
                stage.memory,
                0,
                self.samples_at + 8,
                stage.size,
                coherence.atom,
            );
            if let Err(error) = coherence.settle_checked(core, Point::Staging, written.as_slice()) {
                report(&format!(
                    "pair {} staging invalidate failed ({error:?})",
                    self.index
                ));
                return;
            }
        }
        if let Err(error) = self.write() {
            report(&format!(
                "pair {} could not be written ({error})",
                self.index
            ));
        } else {
            display_trace::note("m2v_display_capture_retired", &self.trace_values());
        }
    }

    fn write(&self) -> io::Result<()> {
        let directory = self.config.directory.join(format!(
            "display-capture-{}-{}-{}",
            std::process::id(),
            self.config.start,
            self.index
        ));
        fs::create_dir_all(&self.config.directory)?;
        fs::create_dir(&directory)?;
        for (name, range) in [
            ("input-image.bin", &self.image[0]),
            ("input-backing.bin", &self.backing[0]),
            ("target-image.bin", &self.image[1]),
            ("target-backing.bin", &self.backing[1]),
        ] {
            self.write_bytes(&directory.join(name), range)?;
        }
        let [queue, sequence, object] = self.work;
        let mut metadata = format!(
            "version=1 phase=render-end-before-copyback index={} \
             queue={queue} sequence={sequence} object={object} command={} pipeline={} \
             input_stage=fragment input_slot={} color_slot={}\n",
            self.index,
            self.command.as_raw(),
            self.candidate.pipeline.as_raw(),
            self.candidate.slot,
            self.candidate.color,
        );
        self.candidate.input.describe(&mut metadata, "input");
        self.candidate.target.describe(&mut metadata, "target");
        let binding = &self.candidate.binding;
        let place = match binding.place {
            DrawPlace::Push(offset) => format!("place=push offset={offset}"),
            DrawPlace::Block(block, offset) => format!(
                "place=ring block={block} offset={offset} ring_address={:#x}",
                binding.ring_address.unwrap_or(0)
            ),
        };
        let owner = self
            .current_owner
            .map_or_else(|| "unavailable".into(), |owner| owner.to_string());
        let mut draw =
            format!(
            "binding resource_id={:#018x} {place} push_recorded={} device={} set={} element={} \
             expected_index={} expected_owner={} expected_view={} owner_at_record={owner}\n{}",
            binding.resource_id, binding.push_recorded, self.descriptor.device.as_raw(),
            self.descriptor.set.as_raw(), self.descriptor.element, binding.expected_index,
            binding.expected_owner, binding.expected_view.as_raw(), self.candidate.draw);
        match self.samples {
            Samples::Precise(_) => {
                // SAFETY: retirement made the query's 64-bit result in this staging range
                // visible to the host. No other work uses this staging allocation.
                let samples = unsafe {
                    self.stage()
                        .host(self.samples_at)
                        .get()
                        .as_ptr()
                        .cast::<u64>()
                        .read_unaligned()
                };
                let _ = writeln!(draw, "occlusion result=precise passed_samples={samples}");
            }
            Samples::Unavailable(reason) => {
                let _ = writeln!(draw, "occlusion result=unavailable reason={reason}");
            }
        }
        fs::write(directory.join("draw.txt"), draw)?;
        fs::write(directory.join("capture.txt"), metadata)
    }

    fn write_bytes(&self, path: &Path, range: &Range<u64>) -> io::Result<()> {
        // SAFETY: the copy into this range completed and is visible to the host. No other
        // command uses this staging allocation, which is mapped and held by `self`.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.stage().host(range.start).get().as_ptr(),
                (range.end - range.start) as usize,
            )
        };
        fs::write(path, bytes)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let mut watched = crate::device::lock(&DESCRIPTORS);
        watched[self.index as usize] = None;
        WATCHES.fetch_and(!(1 << self.index), Relaxed);
        drop(watched);
        if let Some(stage) = self.stage.take() {
            // SAFETY: the completion callback has finished reading the region, or it was
            // dropped without a submission. Neither case leaves a GPU use pending.
            unsafe { stage.free(&self.core) };
        }
        if !self.retired {
            report(&format!(
                "pair {} had no successful GPU retirement",
                self.index
            ));
        }
    }
}
