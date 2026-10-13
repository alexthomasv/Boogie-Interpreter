//! Append-only raw trace log: one record per trace event.
//!
//! For expensive benchmarks (e.g. 2048-bit RSA) the in-memory dedup
//! `TraceAccumulator` blows up RAM because `iter_id` is unique per write —
//! dedup cannot collapse anything. This module streams every record to a
//! zstd-wrapped file instead; a separate Python pass merges the raw log
//! into the standard compact-v3 format.
//!
//! On-disk format:
//!   header (in frame 0):
//!     magic = b"SWRL"                4 bytes
//!     version = 3                    1 byte
//!     var_table_len (u32 LE)         4 bytes
//!     var_table = [len:u16, bytes]*  variable
//!     block_table_len (u32 LE)       4 bytes
//!     block_table = [len:u16, bytes]*variable
//!   records (repeated across frames 1..N):
//!     kind (u8)    1 byte  — event kind (see below)
//!     var_id (u32) 4 bytes — variable id, or context id for `b'I'`
//!     pc (u32)     4 bytes — pc, or parent context id for `b'I'`
//!     block_id(u32)4 bytes — block id, or loop header block id for `b'I'`
//!     value(i64)   8 bytes
//!     iter_id(u32) 4 bytes — context id, or depth for `b'I'`
//!   = 25 bytes/record
//!
//! SWRL v3 retains the v2 `W`/`R`/`I` events and adds the ordered state
//! events needed to reconstruct an exact concrete pre-state:
//!
//! * `S` — authoritative initial scalar value (virtual pc 0),
//! * `P` — statement PRE visit, emitted before any operation in that statement,
//! * `U` — scalar write whose exact value is unavailable (state invalidation).
//!
//! A `P` record has no variable, so its `var_id` is [`NO_VAR_ID`].  A `U`
//! record stores an [`UNKNOWN_REASON_*`] code in `value`.  Record position in
//! the decompressed, concatenated frame stream is the authoritative event
//! order.  There is deliberately no redundant sequence field: writers append
//! from one execution thread, and frame boundaries are record-aligned.
//!
//! Memory-state events (additive within SWRL v3; every reader skips kinds it
//! does not define, so a log without them stays readable and carries no
//! memory authority).  `var_id` is always the memory-map variable.  A cell
//! event says what the Boogie program's array holds at one index after the
//! event: the *program value*.  In the bit-vector encoding an array element is
//! one interpreter cell, so the program value is the cell.  In the integer
//! encoding SMACK defines `$store.iN(M, p, v)` as `M[p := v]` for every width
//! while the interpreter splits a store wider than the array's element into
//! little-endian element cells; the program value of `M[p]` is then `v`, and
//! the other cells the split wrote are not elements that store wrote.
//!
//! * `D` — the map exists from this point: `value = index_bits |
//!   element_bits << 8`.  Emitted once per map, before any other memory event
//!   of that map (in the entry snapshot, or when a map-to-map assignment
//!   creates the variable's map).  A map's `D` is the authority that every
//!   later change of that map in this execution is recorded.
//! * `N` — one initialized cell of the entry memory state (pc 0); `value` is
//!   its program value (in the integer encoding, the base cell of an input
//!   element wider than the array element holds that element's value).
//! * `M` — after the statement at `pc`, the cell's program value is `value`
//!   (a store whose access starts at this cell and whose stored value the
//!   interpreter holds exactly at the access width, a memset cell, an
//!   external-read byte).
//! * `X` — the statement at `pc` (or, at pc 0, the entry state) changed the
//!   interpreter's cell, but the trace does not determine its program value:
//!   a non-base cell of a split store (integer encoding), a stored value the
//!   interpreter cannot hold at the access width (masked or folded), or a
//!   store evaluated outside a single-target assignment.  `value` is the
//!   interpreter's cell after the statement.
//! * `G` — the `Y` records of this map that follow, up to the next `G` of the
//!   map, copy cells of map `block_id` (a variable id) as that map was
//!   immediately before this record.
//! * `Y` — the cell now holds a copy of the source cell whose address is
//!   `value`, read from the map named by the latest `G` of this map
//!   (memcpy, memmove, a preserve-merge's copied cells).
//! * For `N`, `M`, `X` and `Y` the cell address (already reduced by the map's
//!   index mask: exactly the key the VM stores) is split over the two u32
//!   fields, `block_id` = low 32 bits and `iter_id` = high 32 bits.
//! * `C` — every cell of the map now reads 0 (havoc/clear of a map).
//! * `K` — the map was replaced by a copy of map `value` (a variable id):
//!   every cell now holds what that source map held immediately before this
//!   record.
//!
//! An uninitialized cell reads 0 in the VM, so a cell with no `N`/`M`/`X`/`Y`
//! since the map's `D` (and no later `C`/`K`) reads 0.  The interpreter's cell
//! is the program value masked to the element width (the low element of a
//! wider value) for `N`/`M`, `value` for `X`, the source's cell for `Y`.
//!
//! All fields are little-endian. The byte stream is wrapped in one or
//! more zstd frames concatenated into a single file. Each frame is
//! 25-byte-record-aligned (frames are closed only on record boundaries)
//! so `raw_log_reader` can decompress them in parallel without records
//! straddling frame boundaries. Frame 0 is header-only; frames 1..N
//! carry records. The writer closes a frame every ~64 MiB
//! uncompressed, giving ~50 frames for a pkcs1-sized trace.

use crate::opcodes::NameTable;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"SWRL";
pub const VERSION: u8 = 3;
pub const RECORD_SIZE: usize = 1 + 4 + 4 + 4 + 8 + 4;

pub const OP_WRITE: u8 = b'W';
pub const OP_READ: u8 = b'R';
pub const OP_ITER_CONTEXT: u8 = b'I';
pub const OP_INITIAL_SCALAR: u8 = b'S';
pub const OP_PRE_PC: u8 = b'P';
pub const OP_UNKNOWN_WRITE: u8 = b'U';
/// Memory-state events (see the module documentation).
pub const OP_MEM_DECLARE: u8 = b'D';
pub const OP_MEM_INITIAL: u8 = b'N';
pub const OP_MEM_WRITE: u8 = b'M';
pub const OP_MEM_CLEAR: u8 = b'C';
pub const OP_MEM_COPY: u8 = b'K';
pub const OP_MEM_UNDETERMINED: u8 = b'X';
pub const OP_MEM_COPY_SOURCE: u8 = b'G';
pub const OP_MEM_CELL_COPY: u8 = b'Y';

/// Split a cell address over the `block_id` (low) / `iter_id` (high) fields
/// of an `N`, `M`, `X` or `Y` record.
#[inline]
pub fn split_mem_address(address: i64) -> (u32, u32) {
    let bits = address as u64;
    (bits as u32, (bits >> 32) as u32)
}

/// Inverse of [`split_mem_address`].
#[inline]
pub fn join_mem_address(low: u32, high: u32) -> i64 {
    (((high as u64) << 32) | low as u64) as i64
}

/// Sentinel in the `var_id` field for events (currently `P`) that are tied to
/// a program point rather than a variable.
pub const NO_VAR_ID: u32 = u32::MAX;

/// `U.value`: an exact mathematical integer did not fit the raw log's i64
/// value field.  The consumer must treat the variable as unknown until a later
/// `S` or `W`, never wrap or clamp this value.
pub const UNKNOWN_REASON_BIG_INT: i64 = 1;

/// `U.value`: a verifier assumption the VM does not enforce
/// (`Stmt::VerifierAssume`) was false in a `check_verifier_assumes` run, and
/// this variable held the VM's stand-in for a value the model leaves
/// arbitrary.  The model's value satisfies the assumption and is not
/// recorded, so the variable is unknown until a later `S` or `W`.
pub const UNKNOWN_REASON_VERIFIER_ASSUME: i64 = 2;

/// Number of zstd encoder worker threads. Multi-worker encoding within
/// a SINGLE frame uses worker threads internally but still produces
/// one frame. Our parallelism comes from emitting multiple frames via
/// explicit frame boundaries (see `FRAME_FLUSH_BYTES`), so we set this
/// low — 4 is enough for the per-frame compression itself.
const ENCODER_WORKERS: u32 = 4;

/// Uncompressed bytes-per-frame threshold. After this many bytes are
/// written to the current frame, the writer closes it and starts a new
/// one. 64 MiB matches the Python writer's `FRAME_FLUSH_BYTES`.
const FRAME_FLUSH_BYTES: u64 = 64 * 1024 * 1024;

/// Records are staged in an in-process buffer and handed to the zstd
/// encoder in chunks of this size, instead of one FFI call per 25-byte
/// record. Must be a multiple of `RECORD_SIZE` so frame rolls (which
/// only happen after a drain) stay record-aligned.
const RECORD_BUF_BYTES: usize = 2621 * RECORD_SIZE; // ~64 KiB

/// Streaming raw-log writer. Buffers records and flushes to a zstd-wrapped
/// file. Call `write_header` exactly once, then `record` as many times as
/// needed, then `finish`.
///
/// The writer emits a *multi-frame* zstd file: a new frame is started
/// every ``FRAME_FLUSH_BYTES`` uncompressed bytes, and frame 0 is
/// dedicated to the SWRL header. This lets the reader parallel-decode
/// frames 1..N. When the trace is smaller than `FRAME_FLUSH_BYTES`,
/// you get exactly 2 frames — the header-only frame 0 and a single
/// record frame — which still works with the parallel-or-sequential
/// reader.
pub struct RawLogWriter {
    /// Underlying file wrapped in a buffered writer. The zstd encoder
    /// is re-created on every frame boundary; we keep the raw BufWriter
    /// across frames so all frames go to the same file.
    inner: Option<BufWriter<File>>,
    /// Active encoder (``Some`` between frame-start and frame-close).
    enc: Option<zstd::stream::write::Encoder<'static, BufWriter<File>>>,
    /// Staged records not yet handed to the encoder (see `RECORD_BUF_BYTES`).
    buf: Vec<u8>,
    /// Uncompressed bytes written to the current frame. Reset on
    /// ``close_frame``.
    frame_bytes: u64,
    /// Number of records appended so far.
    pub count: u64,
}

impl RawLogWriter {
    /// Open a new raw log at `path`. zstd compression level 3 matches what
    /// the Python-side `write_trace_binary_v2` uses.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let file = File::create(path)?;
        let buf = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let mut w = Self {
            inner: Some(buf),
            enc: None,
            buf: Vec::with_capacity(RECORD_BUF_BYTES),
            frame_bytes: 0,
            count: 0,
        };
        w.start_new_frame()?;
        Ok(w)
    }

    /// Wrap the inner BufWriter in a fresh zstd encoder. Called at
    /// construction and after every ``close_frame``.
    fn start_new_frame(&mut self) -> std::io::Result<()> {
        debug_assert!(self.enc.is_none());
        let inner = self
            .inner
            .take()
            .expect("start_new_frame called without inner");
        let mut enc = zstd::stream::write::Encoder::new(inner, 3)?;
        let _ = enc.multithread(ENCODER_WORKERS);
        self.enc = Some(enc);
        self.frame_bytes = 0;
        Ok(())
    }

    /// Finalise the current frame (closes the zstd frame, writing the
    /// frame footer + checksum) and immediately start a new one so the
    /// caller can continue writing records.
    fn roll_frame(&mut self) -> std::io::Result<()> {
        self.drain_buf()?;
        let enc = self
            .enc
            .take()
            .expect("roll_frame called with no active encoder");
        let inner = enc.finish()?;
        self.inner = Some(inner);
        self.start_new_frame()
    }

    /// Hand all staged records to the zstd encoder. Buffer drains are the
    /// only points where frame accounting advances, so frames always close
    /// on record boundaries (the buffer holds whole records only).
    fn drain_buf(&mut self) -> std::io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let enc = self.enc.as_mut().expect("writer uninitialised");
        enc.write_all(&self.buf)?;
        self.frame_bytes += self.buf.len() as u64;
        self.buf.clear();
        Ok(())
    }

    /// Write the header (magic + version + var/block name tables). Must be
    /// called once before any records. The header occupies frame 0
    /// exclusively — we close the frame immediately after the header so
    /// the reader can read the SWRL table by decompressing a tiny
    /// prefix of the file.
    pub fn write_header(
        &mut self,
        var_names: &NameTable,
        block_names: &[String],
    ) -> std::io::Result<()> {
        let enc = self.enc.as_mut().expect("writer uninitialised");
        enc.write_all(MAGIC)?;
        enc.write_all(&[VERSION])?;
        write_name_table(enc, var_names.len(), var_names.iter())?;
        write_name_table(
            enc,
            block_names.len(),
            block_names.iter().map(String::as_str),
        )?;
        self.roll_frame()?;
        Ok(())
    }

    /// Append a single trace record. Records are staged in `self.buf` and
    /// pushed to the zstd encoder in ~64 KiB chunks — one libzstd call per
    /// chunk instead of one per record.
    #[inline]
    pub fn record(
        &mut self,
        kind: u8,
        var_id: u32,
        pc: u32,
        block_id: u32,
        value: i64,
        iter_id: u32,
    ) -> std::io::Result<()> {
        let mut rec = [0u8; RECORD_SIZE];
        rec[0] = kind;
        rec[1..5].copy_from_slice(&var_id.to_le_bytes());
        rec[5..9].copy_from_slice(&pc.to_le_bytes());
        rec[9..13].copy_from_slice(&block_id.to_le_bytes());
        rec[13..21].copy_from_slice(&(value as u64).to_le_bytes());
        rec[21..25].copy_from_slice(&iter_id.to_le_bytes());
        self.buf.extend_from_slice(&rec);
        self.count += 1;
        if self.buf.len() >= RECORD_BUF_BYTES {
            self.drain_buf()?;
            if self.frame_bytes >= FRAME_FLUSH_BYTES {
                self.roll_frame()?;
            }
        }
        Ok(())
    }

    /// Flush the zstd encoder and close the underlying file. The
    /// reader's ``scan_frame_ranges`` filters out zero-content trailing
    /// frames that can appear if the last record happens to land
    /// exactly on a ``FRAME_FLUSH_BYTES`` boundary.
    pub fn finish(mut self) -> std::io::Result<u64> {
        self.drain_buf()?;
        let count = self.count;
        let enc = self.enc.take().expect("writer uninitialised at finish");
        let buf = enc.finish()?;
        let mut file = buf.into_inner().map_err(|e| e.into_error())?;
        file.flush()?;
        Ok(count)
    }
}

fn write_name_table<'a, W, I>(w: &mut W, len: usize, names: I) -> std::io::Result<()>
where
    W: Write,
    I: IntoIterator<Item = &'a str>,
{
    w.write_all(&(len as u32).to_le_bytes())?;
    for name in names {
        let bytes = name.as_bytes();
        // Cap at u16::MAX — Boogie identifiers are always tiny so this is
        // just a format guard, never expected to trip.
        let len = bytes.len().min(u16::MAX as usize) as u16;
        w.write_all(&len.to_le_bytes())?;
        w.write_all(&bytes[..len as usize])?;
    }
    Ok(())
}
