//! Events: Metal's event values, carried by timeline semaphores that count the events' signals,
//! and the host floor of a shared event.
//!
//! **The semaphore counts signals.** An event's semaphore does not take Metal's values: the k-th
//! signal the submit thread hands to `vkQueueSubmit2` signals it to k, and the event keeps each
//! pending signal's count with its Metal value ([`EventState::pending`]). Metal's values only
//! rise, so the counts and the values rise together, and the event's value is the value of the
//! signal its semaphore's count reached. So no signal lies further from the semaphore's value, or
//! from any signal pending on it, than the signals pending on it, which Vulkan bounds by the
//! device's `maxTimelineSemaphoreValueDifference` (`VUID-VkSubmitInfo2-semaphore-03883`; at least
//! 2,147,483,647), whatever Metal's values jump by: a first signal of `u64::MAX`, or a GPU signal
//! just above a host value far above the last GPU signal, moves the semaphore by one. A wait for a
//! Metal value waits for the count of the first pending signal that reaches it. The runtime
//! submits no semaphore wait for an event (`crate::submit`'s `stage`), so only signals are bound.
//! A count of 64 bits does not wrap: at one signal a nanosecond it would take 2^64 ns, about 584
//! years.

use crate::command::DeviceLoss;
use crate::counters::Gauge;
use crate::device::{lock, Core, Device};
use crate::error::Error;
use crate::reaper::{Free, Job};
use ash::vk;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, TryLockError, Weak};
use std::time::{Duration, Instant};

/// `MTLEvent`: a timeline semaphore that counts the event's signals, each count standing for its
/// signal's Metal value (the module doc).
///
/// Metal's values only rise, so a signal not above the highest value already submitted or set
/// changes nothing (an Apple M3 Max keeps the higher of two signals in either order: the
/// conformance case `event-highest-signal`): the submit thread leaves it out, and it takes no
/// count. A cheap handle: clones share one event. It holds the device.
#[derive(Clone)]
pub struct Event {
    inner: Arc<EventInner>,
    device: Device,
}

/// `MTLSharedEvent`: an [`Event`] the host also reads, sets and waits on.
///
/// A host set raises a floor and never signals the semaphore, so it never conflicts with a GPU
/// signal already submitted. `newSharedEventHandle` has no counterpart: one device serves every
/// guest process.
#[derive(Clone)]
pub struct SharedEvent {
    event: Event,
}

/// A weak reference to a shared event, including the lifetime of in-flight GPU uses.
pub struct WeakSharedEvent(Weak<EventInner>);

impl WeakSharedEvent {
    /// Recovers the event while the device still owns a live reference to it.
    pub fn upgrade(&self, device: &Device) -> Option<SharedEvent> {
        let inner = self.0.upgrade()?;
        inner.is_of(device.core()).then(|| SharedEvent {
            event: Event {
                inner,
                device: device.clone(),
            },
        })
    }

    /// Whether the event still has a strong reference.
    pub fn is_live(&self) -> bool {
        self.0.strong_count() != 0
    }
}

/// A monotonic shared event whose published value belongs to an external authority.
/// Vulkan's per-event semaphore only confirms the retirement of this runtime's signals.
pub trait SharedEventTimeline: Send + Sync {
    /// Current published value, including CPU signals from other clients.
    fn value(&self) -> u64;
    /// Publishes a signal without reducing the current value.
    fn publish(&self, value: u64) -> std::io::Result<()>;
    /// Waits for `value()` to reach `target` within `timeout` when backed by a kernel waitqueue.
    /// An interruption can return `Some(false)`. The runtime rechecks the value, pending
    /// signal loss and the caller's original deadline before waiting again.
    fn wait(&self, target: u64, timeout: Duration) -> Option<bool> {
        let _ = (target, timeout);
        None
    }
}

/// Host visibility work attached to an encoded external event signal. Set it before committing
/// the command buffer. After the GPU signal retires, the runtime settles Vulkan's mappings,
/// runs this work, then publishes the external event value and resumes its Vulkan submissions.
#[derive(Clone, Default)]
pub struct EventSignalVisibility(Arc<SignalVisibility>);

#[derive(Default)]
struct VisibilityState {
    merge: Option<Box<dyn FnOnce() + Send>>,
    finished: bool,
}

#[derive(Default)]
struct SignalVisibility {
    state: Mutex<VisibilityState>,
    changed: Condvar,
}

impl EventSignalVisibility {
    /// Sets the backing's synchronous visibility operation. It must not call back into the
    /// runtime or wait for further GPU work. Consecutive signals without GPU work between them
    /// share a visibility operation.
    pub fn set(&self, merge: impl FnOnce() + Send + 'static) {
        let mut state = lock(&self.0.state);
        if !state.finished {
            state.merge = Some(Box::new(merge));
        }
    }

    pub(crate) fn armed(&self) -> bool {
        // Submission holds WorkState here. A merge can drop the last backing claim,
        // whose release takes WorkState. Keep a busy write in the dependency list:
        // synchronize() will wait for it after submission has released WorkState.
        match self.0.state.try_lock() {
            Ok(state) => state.merge.is_some(),
            Err(TryLockError::WouldBlock) => true,
            Err(TryLockError::Poisoned(err)) => err.into_inner().merge.is_some(),
        }
    }

    /// Makes a completed use's writes visible once and waits for a concurrent merge of them.
    pub fn synchronize(&self) {
        let mut state = lock(&self.0.state);
        if let Some(merge) = state.merge.take() {
            merge();
        }
    }

    /// A failed backing operation must never transfer data from a stale device mapping.
    pub(crate) fn discard(&self) {
        let merge = lock(&self.0.state).merge.take();
        drop(merge);
    }

    pub(crate) fn finish(&self) {
        let mut state = lock(&self.0.state);
        state.finished = true;
        self.0.changed.notify_all();
    }

    pub(crate) fn wait(&self) {
        let mut state = lock(&self.0.state);
        while !state.finished {
            state = self
                .0
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

pub(crate) struct PendingSignal {
    pub(crate) serial: u64,
    pub(crate) value: u64,
    pub(crate) visibility: Option<EventSignalVisibility>,
}

/// Check an external value only while work is blocked on it.
pub(crate) const EXTERNAL_EVENT_POLL: Duration = Duration::from_millis(2);

/// What a listener of a shared event runs: the event's value when it fires.
pub(crate) type Listener = Box<dyn FnOnce(u64) + Send>;

/// The event itself: what command buffers and the completion thread hold.
pub(crate) struct EventInner {
    pub(crate) semaphore: vk::Semaphore,
    pub(crate) external: Option<Arc<dyn SharedEventTimeline>>,
    core: Arc<Core>,
    pub(crate) state: Mutex<EventState>,
    /// Signalled whenever the value the host sees rises, and at a loss.
    changed: Condvar,
    /// The highest value the GPU's signals raised before which the Shared memory command buffers
    /// in flight may write was settled for the host (`crate::coherence`); 0, and never read, where
    /// the Shared type is host-coherent.
    settled: AtomicU64,
    /// The highest count of the semaphore a host wait confirmed ([`EventInner::confirm`]).
    confirmed: AtomicU64,
}

pub(crate) struct EventState {
    /// The highest value of a signal handed to `vkQueueSubmit2`.
    pub(crate) submitted: u64,
    /// The signals handed to `vkQueueSubmit2`: the count the last of them signals the semaphore
    /// to.
    pub(crate) signals: u64,
    /// The highest value the host set.
    pub(crate) floor: u64,
    /// The value of the signal whose count the completion thread has seen, the highest seen.
    observed: u64,
    /// The semaphore's count the completion thread has seen.
    observed_count: u64,
    /// Vulkan serial and published value of each unseen signal, in submission order.
    pub(crate) pending: VecDeque<PendingSignal>,
    /// In the completion thread's watch list: while signals are pending.
    pub(crate) watched: bool,
    listeners: Vec<(u64, Listener)>,
    /// The device was lost while signals were pending: they never come.
    lost: bool,
}

impl Device {
    /// `newEvent`.
    ///
    /// Err: [`Error::Vulkan`] where the semaphore cannot be made.
    pub fn new_event(&self) -> Result<Event, Error> {
        self.event(None)
    }

    fn event(&self, external: Option<Arc<dyn SharedEventTimeline>>) -> Result<Event, Error> {
        let core = self.core();
        let semaphore = timeline(&core.device)?;
        core.counters.rise(Gauge::Events);
        Ok(Event {
            inner: Arc::new(EventInner {
                semaphore,
                external,
                core: Arc::clone(core),
                state: Mutex::new(EventState {
                    submitted: 0,
                    signals: 0,
                    floor: 0,
                    observed: 0,
                    observed_count: 0,
                    pending: VecDeque::new(),
                    watched: false,
                    listeners: Vec::new(),
                    lost: false,
                }),
                changed: Condvar::new(),
                settled: AtomicU64::new(0),
                confirmed: AtomicU64::new(0),
            }),
            device: self.clone(),
        })
    }

    /// `newSharedEvent`.
    ///
    /// A command buffer that waits for a value of it is `Scheduled` as it is submitted, while its
    /// commands wait on the GPU for the signaller's, as one that waits for an [`Event`]'s value
    /// is: Apple's
    /// MTLCommandBuffer.h describes `MTLCommandBufferStatusScheduled` as "All dependencies have
    /// been resolved and the command buffer has been scheduled for execution", and
    /// `encodeWaitForEvent:value:` as a command that "pauses execution of this command buffer
    /// until the specified event reaches a given value", so execution pauses after scheduling.
    /// What differs: the M3 Max (`event-wait-behind-a-running-signal`) holds a command buffer that
    /// waits for a shared event's value not yet reached at `Committed`, with no scheduled handler
    /// run, and its queue's next one with it, and holds none for an `MTLEvent`. Documented Metal
    /// states no such hold, and rt keeps none (docs/API.md, accepted differences) but for a
    /// signal its queue holds for room ([`CommandBufferStatus::Scheduled`](crate::CommandBufferStatus::Scheduled)).
    ///
    /// Err: [`Error::Vulkan`] where the semaphore cannot be made.
    pub fn new_shared_event(&self) -> Result<SharedEvent, Error> {
        Ok(SharedEvent {
            event: self.new_event()?,
        })
    }

    /// Makes a shared event backed by a monotonic external timeline. The runtime checks the
    /// authoritative value before submitting waiting segments and publishes signals after a
    /// Vulkan host wait confirmed their retirement.
    pub fn shared_event_with_timeline(
        &self,
        timeline: Arc<dyn SharedEventTimeline>,
    ) -> Result<SharedEvent, Error> {
        Ok(SharedEvent {
            event: self.event(Some(timeline))?,
        })
    }
}

/// A new timeline semaphore at 0.
pub(crate) fn timeline(device: &ash::Device) -> Result<vk::Semaphore, Error> {
    let mut kind = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
    // SAFETY: the device is live, and timeline semaphores are in the floor.
    unsafe { device.create_semaphore(&info, None) }.map_err(Error::vulkan("vkCreateSemaphore"))
}

impl Event {
    /// The event, for the command buffers that wait on it and signal it.
    pub(crate) fn inner(&self) -> &Arc<EventInner> {
        &self.inner
    }

    /// No Metal counterpart: the device the event was made on.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl Event {
    /// No Metal counterpart (`MTLEvent` has no `signaledValue`, which `MTLSharedEvent` adds):
    /// the event's value, read as [`SharedEvent::signaled_value`] reads it, for a consumer that
    /// keeps it across a process's end ([`restore_signaled_value`](Self::restore_signaled_value)).
    pub fn signaled_value(&self) -> u64 {
        let inner = &self.inner;
        if let Some(timeline) = &inner.external {
            return timeline.value();
        }
        let (signalled, floor) = {
            let state = lock(&inner.state);
            // A lost device answers with what was seen before the loss.
            let signalled = inner
                .reached(&state, None)
                .map_or(state.observed, |reached| reached.max(state.observed));
            (signalled, state.floor)
        };
        if let Some(coherence) = &inner.core.coherence {
            inner.seen(coherence, signalled);
        }
        signalled.max(floor)
    }

    /// No Metal counterpart (`MTLEvent` takes no value from the host; `MTLSharedEvent`'s
    /// `setSignaledValue:` is the nearest, and does the same): raises the event's value to
    /// `value`, an earlier event's [`signaled_value`](Self::signaled_value), as the host's floor.
    /// A value not above the floor changes nothing. The semaphore is never signalled from the
    /// host: it counts the event's GPU signals, not their values (the module doc), so a GPU
    /// signal above `value` is the semaphore's next count, and one at or below it is left out,
    /// as after a host's set. A command buffer that waits for `value` or below goes at once, and
    /// a host wait it meets ends.
    pub fn restore_signaled_value(&self, value: u64) {
        let inner = &self.inner;
        if let Some(timeline) = &inner.external {
            if let Err(error) = timeline.publish(value) {
                eprintln!("shared timeline CPU publication failed: {error}");
                inner.lose();
            }
            inner.core.work.poke();
            inner.core.done.fire(&inner.core, Arc::clone(inner));
            return;
        }
        let reached = {
            let mut state = lock(&inner.state);
            if value <= state.floor {
                return;
            }
            state.floor = value;
            inner.changed.notify_all();
            state.listeners.iter().any(|(at, _)| *at <= value)
        };
        let core = &inner.core;
        core.work.poke();
        if reached {
            core.done.fire(core, Arc::clone(inner));
        }
    }
}

impl SharedEvent {
    /// `signaledValue`: the higher of the value of the signal the semaphore's count reached and the
    /// host's floor, that count being one a host wait confirmed: a counter read finds it, and a
    /// wait with a timeout of 0 confirms it where it is above the count last confirmed. Where the
    /// value rose since the host last saw it, the Shared memory command buffers in flight may
    /// write is flushed and invalidated first (`crate::coherence`), so the host reads what the GPU
    /// wrote before its signal.
    pub fn signaled_value(&self) -> u64 {
        self.event.signaled_value()
    }

    /// `setSignaledValue:`: raises the host's floor to `value`; a value not above it changes
    /// nothing. The semaphore is never signalled from the host. Segments the submit thread holds
    /// and host waits that the new value meets go on, and listeners it reaches run.
    pub fn set_signaled_value(&self, value: u64) {
        self.event.restore_signaled_value(value);
    }

    /// `waitUntilSignaledValue:timeoutMS:`: true once [`signaled_value`](Self::signaled_value)
    /// reaches `value`, false when `timeout` passes first.
    ///
    /// Also false once the device is lost while the signals the wait needs are pending. A wait
    /// that no submitted signal can meet is met only by the host.
    ///
    /// Err: [`Refusal::InScheduledHandler`](crate::Refusal::InScheduledHandler) in a scheduled
    /// handler; [`Refusal::WaitOnOwnThread`](crate::Refusal::WaitOnOwnThread) in a completed
    /// handler or a listener of its device for a value not yet reached, whatever `timeout`: no
    /// false there, since that thread observes the value.
    pub fn wait_until_signaled_value(&self, value: u64, timeout: Duration) -> Result<bool, Error> {
        crate::command::not_in_scheduled_handler()?;
        let inner = &self.event.inner;
        let own = crate::device::on_completion_thread(&inner.core);
        let deadline = Instant::now().checked_add(timeout);
        let mut state = lock(&inner.state);
        loop {
            if let Some(timeline) = inner.external.clone() {
                if timeline.value() >= value {
                    return Ok(true);
                }
                if state.lost {
                    return Ok(false);
                }
                if own {
                    return Err(Error::Refused(crate::Refusal::WaitOnOwnThread));
                }
                // The external wait sleeps on the published value. Losing a pending GPU
                // signal wakes our condition variable, but cannot wake that other queue.
                // Keep the caller's deadline across intervals, including an unbounded wait.
                let interval = deadline.map_or(crate::complete::LOSS_POLL, |end| {
                    end.saturating_duration_since(Instant::now())
                        .min(crate::complete::LOSS_POLL)
                });
                if interval.is_zero() {
                    return Ok(false);
                }
                drop(state);
                if let Some(reached) = timeline.wait(value, interval) {
                    if reached {
                        return Ok(true);
                    }
                    state = lock(&inner.state);
                    continue;
                }
                state = lock(&inner.state);
                if timeline.value() >= value {
                    return Ok(true);
                }
                if state.lost {
                    return Ok(false);
                }
                let interval = interval.min(EXTERNAL_EVENT_POLL);
                state = inner
                    .changed
                    .wait_timeout(state, interval)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
                continue;
            }
            match &inner.core.coherence {
                None => {
                    if state.floor.max(state.observed) >= value
                        || inner
                            .reached(&state, Some(value))
                            .is_ok_and(|reached| reached >= value)
                    {
                        return Ok(true);
                    }
                }
                Some(coherence) => {
                    // What the GPU's signals raised the value to, where the wait is met: their
                    // writes before it are the host's first.
                    let met = match state.floor.max(state.observed) >= value {
                        true => Some(state.observed),
                        false => (inner.reached(&state, Some(value)).ok())
                            .filter(|&reached| reached >= value)
                            .map(|reached| reached.max(state.observed)),
                    };
                    if let Some(signalled) = met {
                        drop(state);
                        inner.seen(coherence, signalled);
                        return Ok(true);
                    }
                }
            }
            if state.lost {
                return Ok(false);
            }
            if own {
                return Err(Error::Refused(crate::Refusal::WaitOnOwnThread));
            }
            state = match deadline {
                None => inner
                    .changed
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                        return Ok(false);
                    };
                    inner
                        .changed
                        .wait_timeout(state, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            };
        }
    }

    /// `notifyListener:atValue:block:`: runs `listener` on the completion thread once
    /// [`signaled_value`](Self::signaled_value) reaches `value`, at once where it already has, with
    /// the event's value then. Metal's block also receives the event; a listener captures what it
    /// needs. A signal the GPU reaches in the middle of a command buffer runs it then, not at the
    /// command buffer's end.
    ///
    /// Err: [`Error::Quiesced`] after [`Device::quiesce`], when no listener runs again.
    pub fn notify_listener(
        &self,
        value: u64,
        listener: impl FnOnce(u64) + Send + 'static,
    ) -> Result<(), Error> {
        let inner = &self.event.inner;
        let core = &inner.core;
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let reached = {
            let mut state = lock(&inner.state);
            state.listeners.push((value, Box::new(listener)));
            value
                <= inner.external.as_ref().map_or_else(
                    || state.observed.max(state.floor),
                    |timeline| timeline.value(),
                )
        };
        if reached {
            core.done.fire(core, Arc::clone(inner));
        }
        Ok(())
    }

    /// A weak reference that can also be recovered while a GPU command retains this event.
    pub fn downgrade(&self) -> WeakSharedEvent {
        WeakSharedEvent(Arc::downgrade(&self.event.inner))
    }

    /// Whether another subsystem owns this event's visible value and lifetime.
    pub fn has_external_timeline(&self) -> bool {
        self.event.inner.external.is_some()
    }

    /// Wakes host waiters, listeners, and the submit thread after an external timeline rose.
    pub fn poke_external(&self) {
        let inner = &self.event.inner;
        inner.changed.notify_all();
        inner.core.work.poke();
        inner.core.done.fire(&inner.core, Arc::clone(inner));
    }

    /// `MTLSharedEvent` as an `MTLEvent`, for the encode calls.
    pub fn as_event(&self) -> &Event {
        &self.event
    }
}

impl EventInner {
    /// Whether the event is `core`'s.
    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.core, core)
    }

    /// Before the host sees `signalled`, a value the GPU's signals raised, on a device whose
    /// Shared type is not host-coherent: where it is above the last value settled, the Shared
    /// memory the command buffers in flight may write is flushed and invalidated
    /// (`crate::coherence::Coherence::signal_seen`), then it is the value settled.
    fn seen(&self, coherence: &crate::coherence::Coherence, signalled: u64) {
        if signalled > self.settled.load(Ordering::Acquire) {
            coherence.signal_seen(&self.core);
            self.settled.fetch_max(signalled, Ordering::AcqRel);
        }
    }

    /// The Metal value of the signal whose count a host wait confirmed ([`confirm`](Self::confirm)),
    /// which a value the host sees that a GPU signal raised never passes. `state` is the event's,
    /// which the caller holds. `lower` is a value the caller waits for: where the count read is
    /// not confirmed, the count of the first signal that reaches `lower` is waited for in its
    /// place ([`EventState::count_reaching`]).
    ///
    /// Err: [`Error::Vulkan`] where the read or a wait fails.
    pub(crate) fn reached(&self, state: &EventState, lower: Option<u64>) -> Result<u64, Error> {
        let lower = lower.and_then(|value| state.count_reaching(value));
        Ok(state.value_of(self.confirm(lower)?))
    }

    /// The semaphore's count a host wait confirmed: a counter read finds the count, and a wait on
    /// it with a timeout of 0 (`complete::reached_by_wait`) confirms it (the completion thread's
    /// module doc). A count read at or below the highest one confirmed asks for no wait. Where the
    /// wait does not confirm the count read, `lower` is waited for instead where it lies between
    /// the two, and otherwise the highest count confirmed stands.
    ///
    /// Err: [`Error::Vulkan`] where the read or a wait fails.
    fn confirm(&self, lower: Option<u64>) -> Result<u64, Error> {
        let confirmed = self.confirmed.load(Ordering::Acquire);
        let read = self.counter()?;
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.core
            .counters
            .event_read(crate::counters::event_step::READ);
        if read <= confirmed {
            return Ok(confirmed);
        }
        let lower = lower.filter(|&lower| confirmed < lower && lower < read);
        for count in std::iter::once(read).chain(lower) {
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            self.core
                .counters
                .event_read(crate::counters::event_step::WAIT);
            let by = crate::complete::reached_by_wait(&self.core.device, self.semaphore, count)
                .map_err(|loss| Error::Vulkan {
                    call: loss.call,
                    result: loss.result,
                })?;
            if by {
                return Ok(self.confirmed.fetch_max(count, Ordering::AcqRel).max(count));
            }
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        {
            use crate::counters::event_step::{NOT_YET, NOT_YET_COMPLETING};
            self.core.counters.event_read(NOT_YET);
            if crate::device::on_completion_thread(&self.core) {
                self.core.counters.event_read(NOT_YET_COMPLETING);
            }
        }
        Ok(confirmed)
    }

    /// The semaphore's count now, as a counter read finds it: no host operation is ordered after
    /// the signal that raised it ([`confirm`](Self::confirm) is).
    fn counter(&self) -> Result<u64, Error> {
        // SAFETY: the semaphore is a timeline semaphore of the device, live while `self` is.
        unsafe { self.core.device.get_semaphore_counter_value(self.semaphore) }
            .map_err(Error::vulkan("vkGetSemaphoreCounterValue"))
    }

    /// On the completion thread: confirms the semaphore's count, waiting for the next pending
    /// signal's count where the count read is not confirmed ([`confirm`](Self::confirm)), and
    /// takes it in ([`observe`](Self::observe)): only a count a host wait confirmed is the event's.
    /// A count read that none confirmed leaves the event watched, and the round's GPU wait blocks
    /// on its next pending signal. Returns whether signals are still pending.
    pub(crate) fn take_in(
        &self,
        fire: &mut Vec<(Listener, u64)>,
    ) -> Result<(bool, bool), DeviceLoss> {
        let next = self.next_pending();
        self.observe(self.confirm(next).ok(), fire)
    }

    /// On the completion thread: takes in the semaphore's `count`, where read: the signals it
    /// reached are seen, and the event's value is the last one's. Wakes the host waits it meets,
    /// and takes out the listeners the event's value now reaches, with that value. Returns
    /// whether signals are still pending.
    pub(crate) fn observe(
        &self,
        counter: Option<u64>,
        fire: &mut Vec<(Listener, u64)>,
    ) -> Result<(bool, bool), DeviceLoss> {
        let mut state = lock(&self.state);
        let mut published = false;
        if let Some(count) = counter.filter(|&counter| counter > state.observed_count) {
            let retired = state
                .pending
                .partition_point(|signal| signal.serial <= count);
            if let (Some(timeline), Some(last)) = (&self.external, retired.checked_sub(1)) {
                if let Some(coherence) = &self.core.coherence {
                    coherence.signal_seen_checked(&self.core)?;
                }
                for visibility in state
                    .pending
                    .iter()
                    .take(retired)
                    .filter_map(|signal| signal.visibility.as_ref())
                {
                    visibility.synchronize();
                }
                if let Err(error) = timeline.publish(state.pending[last].value) {
                    eprintln!("shared timeline GPU publication failed: {error}");
                    return Err(DeviceLoss::of("external timeline publish")(
                        vk::Result::ERROR_DEVICE_LOST,
                    ));
                }
                published = true;
            }
            if let Some(last) = retired.checked_sub(1) {
                state.observed = state.pending[last].value;
            }
            for signal in state.pending.drain(..retired) {
                if let Some(visibility) = signal.visibility {
                    visibility.finish();
                }
            }
            state.observed_count = count;
            self.changed.notify_all();
        }
        let value = self.external.as_ref().map_or_else(
            || state.observed.max(state.floor),
            |timeline| timeline.value(),
        );
        fire.extend(
            state
                .listeners
                .extract_if(.., |(at, _)| *at <= value)
                .map(|(_, listener)| (listener, value)),
        );
        if state.pending.is_empty() {
            state.watched = false;
        }
        Ok((state.watched, published))
    }

    /// At a loss: the pending signals never come, so the host waits for them end.
    pub(crate) fn lose(&self) {
        let mut state = lock(&self.state);
        state.lost = true;
        for signal in state.pending.drain(..) {
            if let Some(visibility) = signal.visibility {
                visibility.finish();
            }
        }
        state.watched = false;
        self.changed.notify_all();
    }

    /// The count the completion thread waits for next: the lowest pending signal's.
    pub(crate) fn next_pending(&self) -> Option<u64> {
        lock(&self.state)
            .pending
            .front()
            .map(|signal| signal.serial)
    }
}

impl EventState {
    /// The Metal value of the signal whose count is `count`: the value of the last signal the
    /// completion thread saw where `count` is at or below the count it saw (0 before any), else
    /// the pending signal's of that count. The counts the host confirms never pass the signals
    /// submitted, so a pending signal has it but after a loss, which forgets them and answers the
    /// value seen.
    fn value_of(&self, count: u64) -> u64 {
        if count <= self.observed_count {
            return self.observed;
        }
        let at = self.pending.partition_point(|signal| signal.serial < count);
        (self.pending.get(at))
            .filter(|signal| signal.serial == count)
            .map_or(self.observed, |signal| signal.value)
    }

    /// The count of the first signal whose Metal value reaches `value`: the count the completion
    /// thread saw where its value does, else the first pending signal's that does; `None` where no
    /// signal submitted reaches it. Both the counts and the values of the pending signals rise.
    fn count_reaching(&self, value: u64) -> Option<u64> {
        if self.observed >= value {
            return Some(self.observed_count);
        }
        let at = self.pending.partition_point(|signal| signal.value < value);
        self.pending.get(at).map(|signal| signal.serial)
    }
}

impl Drop for EventInner {
    fn drop(&mut self) {
        // No pending GPU work names the semaphore: every command buffer that waits on it or
        // signals it holds the event until it retires, and the completion thread holds it while
        // its signals are pending. The reaper destroys it, off the completion thread.
        self.core
            .reaper
            .give(Job::Free(Free::Semaphore(self.semaphore)));
    }
}
