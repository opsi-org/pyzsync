/*
# Copyright (c) 2023-2026 uib GmbH <info@uib.de>
# This code is owned by the uib GmbH, Mainz, Germany (uib.de). All rights reserved.
# License: AGPL-3.0-only
*/

//! Search blocks of a remote file in local files.
//!
//! A window of two blocks is moved over the local file. The rolling checksum (rsum) of the
//! window is looked up in an index of the remote blocks. If the rsum matches, the md4 checksum
//! is compared as well.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read};

use crate::{md4, roll_rsum, rsum_of, BlockInfo, PatchInstruction};

/// Size of the chunks read from the local file.
const READ_CHUNK_SIZE: usize = 1024 * 1024;
/// Bits per block in the filters, a bigger number leads to fewer false positives.
const FILTER_BITS_PER_BLOCK: usize = 16;
const FILTER_MIN_BITS: usize = 1 << 16;
// 8 MiB
const FILTER_MAX_BITS: usize = 1 << 26;

/// A bit set for fast negative checks. It can contain false positives, but no false negatives.
struct BitFilter {
	bits: Vec<u64>,
	shift: u32,
}

impl BitFilter {
	fn new(entries: usize) -> Self {
		let bit_count = (entries * FILTER_BITS_PER_BLOCK)
			.next_power_of_two()
			.clamp(FILTER_MIN_BITS, FILTER_MAX_BITS);
		BitFilter {
			bits: vec![0u64; bit_count / 64],
			shift: 32 - bit_count.trailing_zeros(),
		}
	}

	#[inline(always)]
	fn bit(&self, hash: u32) -> u32 {
		hash.wrapping_mul(0x9E37_79B1) >> self.shift
	}

	fn insert(&mut self, hash: u32) {
		let bit = self.bit(hash);
		self.bits[(bit >> 6) as usize] |= 1u64 << (bit & 63);
	}

	#[inline(always)]
	fn contains(&self, hash: u32) -> bool {
		let bit = self.bit(hash);
		self.bits[(bit >> 6) as usize] & (1u64 << (bit & 63)) != 0
	}
}

#[derive(Default)]
pub struct ScanStats {
	pub rsum_list_lookups: u64,
	pub rsum_map_lookups: u64,
	pub checksum_lookups: u64,
	pub checksum_matches: u64,
}

/// Index of the blocks of the remote file.
pub struct BlockIndex<'a> {
	pub block_size: usize,
	pub block_count: usize,
	checksum_bytes: usize,
	seq_matches: bool,
	rsum_mask: u32,
	block_shift: u32,
	// Filters for fast negative checking.
	// If the filter does not contain the rsum (or the combined rsum),
	// the hash does not exist in the block info.
	rsum_filter: BitFilter,
	key_filter: BitFilter,
	// All blocks sorted by <block-rsum> (combined with the rsum of the following block)
	blocks: Vec<(u32, &'a BlockInfo)>,
}

impl<'a> BlockIndex<'a> {
	pub fn new(
		block_infos: &'a [BlockInfo],
		block_size: usize,
		rsum_bytes: u8,
		checksum_bytes: usize,
		seq_matches: bool,
	) -> Self {
		// There are 2 ** (rsum_bytes * 8) possible rsum hashes.
		let rsum_bits = rsum_bytes * 8;
		let rsum_mask: u32 = if rsum_bits == 32 {
			u32::MAX
		} else {
			(1u32 << rsum_bits) - 1
		};
		let mut rsum_filter = BitFilter::new(block_infos.len());
		let mut key_filter = BitFilter::new(block_infos.len());

		let mut blocks = Vec::with_capacity(block_infos.len());
		for (idx, block_info) in block_infos.iter().enumerate() {
			let mut hash = block_info.rsum & rsum_mask;

			rsum_filter.insert(hash);
			if seq_matches && idx + 1 < block_infos.len() {
				// Combine rsum and rsum of following block
				hash ^= (block_infos[idx + 1].rsum & rsum_mask) << 16;
			}
			key_filter.insert(hash);
			blocks.push((hash, block_info));
		}
		// The sort is stable, blocks with the same hash stay in the order of the blocks.
		blocks.sort_by_key(|(hash, _)| *hash);

		if seq_matches {
			// The last block has no following block. Its key is only its own rsum,
			// which is combined with the rsum of the zero padding after the end of the file.
			rsum_filter.insert(0);
		}

		BlockIndex {
			block_size,
			block_count: block_infos.len(),
			checksum_bytes,
			seq_matches,
			rsum_mask,
			block_shift: if block_size == 2048 { 11 } else { 12 },
			rsum_filter,
			key_filter,
			blocks,
		}
	}

	/// Get the blocks with the given (combined) rsum.
	fn blocks_with_hash(&self, hash: u32) -> &[(u32, &'a BlockInfo)] {
		let start = self.blocks.partition_point(|(h, _)| *h < hash);
		let len = self.blocks[start..].partition_point(|(h, _)| *h == hash);
		&self.blocks[start..start + len]
	}
}

/// Blocks which have been found so far and the instructions to use them.
#[derive(Default)]
pub struct MatchState {
	pub block_ids_found: HashSet<u64>,
	pub patch_instructions: Vec<PatchInstruction>,
}

/// Reads a file in chunks and provides the data from any offset on.
/// The data after the end of the file is filled with zeros.
struct ScanBuffer {
	file: File,
	buf: Vec<u8>,
	// File offset of buf[0]
	start: u64,
	// Number of bytes which must be available from the requested offset on
	min_len: usize,
	eof: bool,
	file_end: u64,
}

impl ScanBuffer {
	fn new(file: File, file_size: u64, min_len: usize) -> Self {
		ScanBuffer {
			file,
			buf: Vec::with_capacity(READ_CHUNK_SIZE + min_len),
			start: 0,
			min_len,
			eof: false,
			file_end: file_size,
		}
	}

	/// Get the data starting at the file offset `pos` with a length of at least `min_len`
	/// and the end of the file. `pos` must not decrease between calls.
	fn data_at(&mut self, pos: u64) -> io::Result<(&[u8], u64)> {
		let mut offset = (pos - self.start) as usize;
		if !self.eof && self.buf.len() - offset < self.min_len {
			// Drop the consumed data and refill the buffer
			self.buf.drain(..offset);
			self.start = pos;
			offset = 0;

			let mut filled = self.buf.len();
			let capacity = READ_CHUNK_SIZE + self.min_len;
			self.buf.resize(capacity, 0);
			while filled < capacity {
				match self.file.read(&mut self.buf[filled..]) {
					Ok(0) => {
						self.eof = true;
						break;
					}
					Ok(read) => filled += read,
					Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
					Err(err) => return Err(err),
				}
			}
			self.buf.truncate(filled);
			if self.eof {
				// The file may have been truncated since its size was read
				self.file_end = self.file_end.min(self.start + filled as u64);
				self.buf.resize(filled + self.min_len, 0);
			}
		}
		Ok((&self.buf[offset..], self.file_end))
	}
}

/// Moves a window over a local file and searches for the blocks of the index.
pub struct Scanner<'a> {
	index: &'a BlockIndex<'a>,
	buffer: ScanBuffer,
	source: i8,
	pos: u64,
	rsum: u32,
	next_rsum: u32,
	// Whether rsum (and next_rsum) belong to the current position
	rsums_valid: bool,
	// Whether the rsum of the window at the current position is the old next_rsum
	reuse_next_rsum: bool,
	pub stats: ScanStats,
}

impl<'a> Scanner<'a> {
	pub fn new(index: &'a BlockIndex<'a>, file: File, file_size: u64, source: i8) -> Self {
		Scanner {
			index,
			buffer: ScanBuffer::new(file, file_size, index.block_size * 2 + 1),
			source,
			pos: 0,
			rsum: 0,
			next_rsum: 0,
			rsums_valid: false,
			reuse_next_rsum: false,
			stats: ScanStats::default(),
		}
	}

	pub fn pos(&self) -> u64 {
		self.pos
	}

	pub fn is_finished(&self, state: &MatchState) -> bool {
		self.pos >= self.buffer.file_end || state.block_ids_found.len() == self.index.block_count
	}

	/// Move the window forward until `limit` is reached, the end of the file is reached
	/// or all blocks have been found.
	pub fn advance(&mut self, state: &mut MatchState, limit: u64) -> io::Result<()> {
		let index = self.index;
		let block_size = index.block_size;
		while self.pos < limit && !self.is_finished(state) {
			let (data, file_end) = self.buffer.data_at(self.pos)?;

			if !self.rsums_valid {
				self.rsum = if self.reuse_next_rsum {
					self.next_rsum
				} else {
					rsum_of(&data[..block_size])
				};
				if index.seq_matches {
					self.next_rsum = rsum_of(&data[block_size..block_size * 2]);
				}
				self.rsums_valid = true;
				self.reuse_next_rsum = false;
			}

			let mut matched = false;
			let hash = self.rsum & index.rsum_mask;
			self.stats.rsum_list_lookups += 1;
			// First look into the rsum filter (fast negative check)
			if index.rsum_filter.contains(hash) {
				let mut key = hash;
				let mut candidate = true;
				if index.seq_matches {
					let next_hash = self.next_rsum & index.rsum_mask;
					key ^= next_hash << 16;
					candidate = index.rsum_filter.contains(next_hash);
				}
				if candidate && index.key_filter.contains(key) {
					self.stats.rsum_map_lookups += 1;
					let candidates = index.blocks_with_hash(key);
					if !candidates.is_empty() {
						// Found some blocks which match the rsum of the current window.
						// Calculate the md4 checksum and reduce it to checksum_bytes.
						let full_checksum = md4::md4(&data[..block_size]);
						let checksum = &full_checksum[..index.checksum_bytes];
						self.stats.checksum_lookups += 1;
						let mut checksum_matched = false;
						for (_, block_info) in candidates {
							if &block_info.checksum[..index.checksum_bytes] != checksum {
								continue;
							}
							// Found a block which also matches the reduced md4 of the window.
							checksum_matched = true;
							// A file can contain several blocks with matching md4 sums.
							// Check if block ID was already handled in the instructions.
							if self.pos + block_info.size as u64 <= file_end
								&& state.block_ids_found.insert(block_info.block_id)
							{
								matched = true;
								state.patch_instructions.push(PatchInstruction {
									source: self.source,
									source_offset: self.pos,
									target_offset: block_info.offset,
									size: block_info.size as u64,
								});
							}
						}
						if checksum_matched {
							self.stats.checksum_matches += 1;
						}
					}
				}
			}

			if matched {
				// A matched local block has been consumed; continue at the next block boundary.
				self.pos += block_size as u64;
				self.rsums_valid = false;
				self.reuse_next_rsum = index.seq_matches;
			} else {
				// No match found, move the window by one byte and update the rolling checksums
				self.rsum = roll_rsum(self.rsum, data[0], data[block_size], index.block_shift);
				if index.seq_matches {
					self.next_rsum = roll_rsum(
						self.next_rsum,
						data[block_size],
						data[block_size * 2],
						index.block_shift,
					);
				}
				self.pos += 1;
			}
		}
		Ok(())
	}
}
