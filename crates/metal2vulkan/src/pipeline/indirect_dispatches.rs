//! GPU-written compute commands with inherited pipeline and buffers.

use super::IndirectDrawLayout;

/// Byte layout of a compute indirect command buffer. Its resource ID is the device address
/// of its header. A command holds the grid (three little-endian u32s), threads per threadgroup
/// (three more), the grid unit (0 for threadgroups, 1 for threads) and a reserved zero word.
/// A reset clears all eight words. The grid of a threadgroup dispatch is in
/// `VkDispatchIndirectCommand` order. Execution must also honor the recorded local size.
#[derive(Clone, Copy, Debug)]
pub struct IndirectDispatchLayout;

impl IndirectDispatchLayout {
    /// The compute header has the same extent as a draw header. Its draw capacity is zero,
    /// so an accidental render write cannot overrun a shorter compute record.
    pub const HEADER_BYTES: u32 = IndirectDrawLayout::HEADER_BYTES;
    /// The offset of the compute capacity in the header.
    pub const CAPACITY_AT: u32 = 4;
    /// Bytes per command, including the reserved word.
    pub const STRIDE: u32 = 32;
    /// Offset of the threads per threadgroup in a command.
    pub const LOCAL_AT: u32 = 12;
    /// Offset of the grid unit in a command.
    pub const EXACT_AT: u32 = 24;

    /// Offset of command `index`, or the whole buffer's size for `index == capacity`.
    pub fn command(index: u32) -> u64 {
        u64::from(Self::HEADER_BYTES) + u64::from(index) * u64::from(Self::STRIDE)
    }

    /// The header for `capacity` commands. Initialize the records themselves to zero.
    pub fn header(capacity: u32) -> [u8; Self::HEADER_BYTES as usize] {
        let mut bytes = [0; Self::HEADER_BYTES as usize];
        for (offset, word) in [
            (Self::CAPACITY_AT, capacity),
            (IndirectDrawLayout::STRIDE_AT, Self::STRIDE),
        ] {
            let at = offset as usize;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}
