"""Streaming `.trace.raw.zst` writer — the canonical trace format.

On-disk layout (little-endian throughout):

  Header (in frame 0):
    magic         = b"SWRL"           4 bytes
    version       = 3                 1 byte
    var_table_len (u32)               4 bytes
    var_table = [len:u16, bytes]*     variable
    block_table_len (u32)             4 bytes
    block_table = [len:u16, bytes]*   variable

  Record (repeated across all frames):
    kind (u8)    1 byte    — event kind (W/R/I plus v3 S/P/U; see below)
    var_id (u32) 4 bytes   — var-table index, or context id for b'I'
    pc (u32)     4 bytes   — pc, or parent context id for b'I'
    block_id(u32)4 bytes   — block-table index, or header block id for b'I'
    value(i64)   8 bytes
    iter_id(u32) 4 bytes   — context id, or depth for b'I'
  = 25 bytes/record

The byte stream is wrapped in a header frame followed by zero or more record
frames, all concatenated into a single .raw.zst file. Each record frame is
25-byte-record-aligned (the
writer only closes a frame on record boundaries), so the reader can
decompress frames independently and concatenate the outputs without
worrying about records straddling frame boundaries.

Multi-frame output unlocks N-way parallel decompression on the reader
side — the writer flushes a new frame every ``FRAME_FLUSH_BYTES``
uncompressed bytes (default 64 MiB), which yields ~50 frames for a
pkcs1-sized trace. The first frame is always header-only; records begin in
frame 1.

SWRL v3 preserves the legacy W/R/I records and adds:

* S: authoritative initial scalar value at virtual pc 0,
* P: exact statement PRE visit (`var_id == NO_VAR_ID`),
* U: scalar write invalidation (`value` is an UNKNOWN_REASON_* code).

Physical decompressed record order is the authoritative event order. There is
deliberately no sequence field: each execution owns one append-only writer and
all zstd frame boundaries are record-aligned.

Memory-state records (additive within v3; readers skip kinds they do not
define).  ``var_id`` is the memory-map variable.  A cell record states the
*program value* of the Boogie array at one index (``native/src/raw_log.rs``
defines it: in the integer encoding a store wider than the array element
writes its value at its base index only, while the interpreter splits it
into element cells):

* D: the map exists from here on; ``value = index_bits | element_bits << 8``.
  Emitted once per map before its other memory records (entry snapshot, or
  when a map-to-map assignment creates the variable's map).
* N: one initialized cell of the entry memory state (pc 0); ``value`` is its
  program value.
* M: after the statement at ``pc`` the cell's program value is ``value``.
* X: the statement (or, at pc 0, the entry state) changed the cell but its
  program value is not determined; ``value`` is the interpreter's cell.
* G: the following Y records of this map copy from map ``block_id`` (a
  variable id) as it was immediately before this record.
* Y: the cell now holds a copy of the source cell at address ``value``.
* N/M/X/Y carry the cell address (reduced by the map's index mask) split as
  ``block_id`` = low 32 bits, ``iter_id`` = high 32 bits.
* C: every cell of the map now reads 0.
* K: the map now holds a copy of map ``value`` (a variable id).

The native VM (``native/src/raw_log.rs``) is the producer; this module only
mirrors the constants.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Optional

import zstandard as zstd


MAGIC = b"SWRL"
VERSION = 3
RECORD_SIZE = 1 + 4 + 4 + 4 + 8 + 4

OP_WRITE = ord("W")
OP_READ = ord("R")
OP_ITER_CONTEXT = ord("I")
OP_INITIAL_SCALAR = ord("S")
OP_PRE_PC = ord("P")
OP_UNKNOWN_WRITE = ord("U")
OP_MEM_DECLARE = ord("D")
OP_MEM_INITIAL = ord("N")
OP_MEM_WRITE = ord("M")
OP_MEM_CLEAR = ord("C")
OP_MEM_COPY = ord("K")
OP_MEM_UNDETERMINED = ord("X")
OP_MEM_COPY_SOURCE = ord("G")
OP_MEM_CELL_COPY = ord("Y")
NO_VAR_ID = 0xFFFFFFFF
UNKNOWN_REASON_BIG_INT = 1

# Uncompressed-bytes threshold at which we close the current zstd frame
# and start a new one. ~64 MiB gives ~50 frames for a pkcs1 trace, which
# is enough to saturate an 8-core parallel decoder without making the
# file index table bloated. Bigger frames reduce parallelism; smaller
# frames add per-frame zstd init overhead.
FRAME_FLUSH_BYTES = 64 * 1024 * 1024


class RawLogWriter:
    """Streaming raw-log writer.

    Usage:

        w = RawLogWriter(path)
        w.write_header(var_names, block_names)  # var_id / block_id are indices here
        for ... :
            w.record(kind, var_id, pc, block_id, value, iter_id)
        w.finish()

    Variable / block ids are caller-assigned u32 indices into the tables
    passed to ``write_header``.  For Python runs the caller builds those
    tables on the fly as new names appear (see
    ``Environment.enable_raw_log``).
    """

    def __init__(self, path: Path | str, level: int = 3):
        self._fh = open(path, "wb")
        self._cctx = zstd.ZstdCompressor(level=level, threads=-1)
        self._writer = self._cctx.stream_writer(self._fh)
        self._buf = bytearray()
        self._flush_threshold = 1 << 20  # 1 MiB
        self.count = 0
        self._header_written = False
        self._finished = False
        # Uncompressed bytes written to the current zstd frame. When this
        # crosses ``FRAME_FLUSH_BYTES`` we close the frame and start a
        # new one so the reader can parallel-decompress.
        self._frame_bytes = 0

    def write_header(self, var_names: list[str], block_names: list[str]) -> None:
        """Serialise the var + block tables.  Must be called exactly once
        before the first ``record``.

        The header goes into frame 0. We then immediately close that
        frame so frame 0 contains ONLY the header — that way the
        reader can parse the header by decompressing just frame 0 and
        parallel-decode record frames without them needing to know
        anything about the header layout. Uncompressed-size impact:
        ~1 MB of table data vs the gigabytes of record data, so
        dedicating a frame to it is nearly free.
        """
        if self._finished:
            raise RuntimeError("raw log writer is already finished")
        if self._header_written:
            raise RuntimeError("raw log header was already written")
        self._header_written = True
        self._writer.write(MAGIC)
        self._writer.write(bytes([VERSION]))
        _write_name_table(self._writer, var_names)
        _write_name_table(self._writer, block_names)
        # Close the header-only frame so records start at frame 1.
        self._writer.flush(zstd.FLUSH_FRAME)
        self._frame_bytes = 0

    def record(self, kind: int, var_id: int, pc: int, block_id: int,
               value: int, iter_id: int) -> None:
        """Append one fixed-width record.

        ``S`` and ``W`` are authoritative exact scalar-state events.  Their
        values must therefore already fit the raw format's signed-i64 field;
        silently wrapping an unbounded Boogie integer would manufacture a
        concrete value that was never executed.  Callers must emit ``U`` when
        an exact value is unavailable.  Legacy diagnostic/mining records keep
        their historical modulo-2**64 encoding.
        """
        if not self._header_written:
            raise RuntimeError("raw log header must be written before records")
        if self._finished:
            raise RuntimeError("raw log writer is already finished")
        INT64_MIN = -(1 << 63)
        INT64_MAX = (1 << 63) - 1
        kind_byte = kind & 0xFF
        if value < INT64_MIN or value > INT64_MAX:
            if kind_byte in (
                    OP_INITIAL_SCALAR, OP_WRITE, OP_UNKNOWN_WRITE):
                raise OverflowError(
                    "exact raw scalar event does not fit signed i64; "
                    "emit OP_UNKNOWN_WRITE instead"
                )
            value = ((value + (1 << 63)) % (1 << 64)) - (1 << 63)
        self._buf.extend(struct.pack('<BIIIqI', kind_byte, var_id, pc,
                                     block_id, value, iter_id))
        self.count += 1
        if len(self._buf) >= self._flush_threshold:
            self._flush()

    def _flush(self) -> None:
        """Flush pending records to the current zstd frame. Also closes
        the frame and starts a new one when the per-frame uncompressed
        size crosses ``FRAME_FLUSH_BYTES``. Frame boundaries are always
        record-aligned because this is the only path from ``self._buf``
        to the compressor and ``self._buf`` only grows by full records.
        """
        if self._buf:
            nbytes = len(self._buf)
            self._writer.write(bytes(self._buf))
            self._buf.clear()
            self._frame_bytes += nbytes
            if self._frame_bytes >= FRAME_FLUSH_BYTES:
                self._writer.flush(zstd.FLUSH_FRAME)
                self._frame_bytes = 0

    def finish(self) -> int:
        """Flush the zstd frame, close the file, return the record count.

        ``zstd.stream_writer.close()`` also closes the underlying file,
        so we only fsync it if still open.
        """
        if not self._header_written:
            raise RuntimeError("raw log header must be written before finish")
        if self._finished:
            raise RuntimeError("raw log writer is already finished")
        self._finished = True
        self._flush()
        self._writer.flush(zstd.FLUSH_FRAME)
        self._writer.close()
        if not self._fh.closed:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
        return self.count


def _write_name_table(writer, names: list[str]) -> None:
    writer.write(struct.pack('<I', len(names)))
    for name in names:
        b = name.encode('utf-8')
        # Cap defensively — Boogie names are tiny, so this is just a format guard.
        if len(b) > 0xFFFF:
            b = b[:0xFFFF]
        writer.write(struct.pack('<H', len(b)))
        writer.write(b)
