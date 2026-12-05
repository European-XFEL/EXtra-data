import bisect
import ctypes
import math
import mmap
import os
import os.path as osp
import platform
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

from .btree import ChunkTree, UnsupportedDataset
from .read_machinery import roi_shape
from .utils import default_num_threads

# Size per read of uncompressed data. 4-44 MiB are all the same speed, but on
# GPFS requests of 48 MiB or more stop overlapping with other threads and drop
# to single-thread speed (~40 -> ~5 GB/s at 16 threads).
SPLIT_BYTES = 32 * 1024 ** 2

# Threads to read with, if there are that many cores. Decompression scales with
# cores (AGIPD: 89k chunks/s on 16 threads, 137k on 40); unfiltered reads are
# flat from 16 when cold and gain ~10% warm up to ~48.
THREADS = 48

# Chunk indexes are looked up for this many datasets at once, reading their
# nodes on LOOKUP_THREADS threads between them.
LOOKUP_DATASETS = 16
LOOKUP_THREADS = 128


def read_debug(msg, *args):
    if os.environ.get('EXTRA_DATA_DIRECT_READ_DEBUG'):
        print('extra_data.direct_read:', msg % args, file=sys.stderr)


# Allocating the output: ------------------------------------------------------

# Output arrays at least this big have their pages spread over the NUMA nodes
INTERLEAVE_MIN_BYTES = 64 * 1024 ** 2

# mbind() has no glibc wrapper, so it's called by number
SYS_MBIND = {'x86_64': 237, 'aarch64': 235}
MPOL_INTERLEAVE = 3


def allocate(shape, dtype, zero=False):
    # A new array to read into, its pages spread round-robin over the NUMA nodes.
    # Otherwise each page goes on the node of the thread that first writes it,
    # and the scheduler often puts most threads on one node, which then has to
    # evict page cache to make room: 480 trains of AGIPD (352 GB) took
    # 6.7-11.5 s that way and 2.2-2.7 s interleaved.
    arr = np.zeros(shape, dtype=dtype) if zero else np.empty(shape, dtype=dtype)
    syscall_nr = SYS_MBIND.get(platform.machine())
    if arr.nbytes < INTERLEAVE_MIN_BYTES or syscall_nr is None or sys.platform != 'linux':
        return arr

    # The whole pages inside the array, which nothing has touched yet. An
    # all-ones mask means every node we're allowed to use.
    start = -(-arr.ctypes.data // mmap.PAGESIZE) * mmap.PAGESIZE
    end = (arr.ctypes.data + arr.nbytes) // mmap.PAGESIZE * mmap.PAGESIZE
    all_nodes = ctypes.c_ulong(-1)
    libc = ctypes.CDLL(None, use_errno=True)
    ret = libc.syscall(
        ctypes.c_long(syscall_nr), ctypes.c_void_p(start), ctypes.c_ulong(end - start),
        ctypes.c_int(MPOL_INTERLEAVE), ctypes.byref(all_nodes), ctypes.c_ulong(65), ctypes.c_uint(0),
    )
    # Failing only costs speed
    if ret != 0:
        read_debug("couldn't interleave %.2f MB over NUMA nodes: %s", arr.nbytes / 1e6,
                   os.strerror(ctypes.get_errno()))
    else:
        read_debug("interleaved %.2f MB over NUMA nodes", arr.nbytes / 1e6)
    return arr


# What's in the file: ---------------------------------------------------------

def sel_block(space):
    # Returns (starts, ends, shape) of the single block selected in a
    # dataspace, with exclusive ends.
    shape = space.get_simple_extent_dims()
    if len(shape) == 0:
        raise UnsupportedDataset("virtual mapping has no dimensions")

    # A selection of as many points as the box around it is all of that box
    starts, ends = space.get_select_bounds()
    ends = tuple(end + 1 for end in ends)
    if space.get_select_npoints() != math.prod(end - start for start, end in zip(starts, ends)):
        raise UnsupportedDataset("virtual mapping is not a single block")

    return starts, ends, shape


class VirtualInfo:
    """Where a virtual dataset gets its data from, cached on the FileAccess.

    Only mappings of contiguous entries along the first dimension are
    supported, which is what EXtra-data creates.
    """
    def __init__(self, dset):
        self.entry_shape = dset.shape[1:]
        # (start, stop, filename, dataset_path, src_start), sorted by `start`:
        # entries [start:stop] of this dataset are entries
        # [src_start:src_start + stop - start] of another one.
        self.maps = []
        dirname = osp.dirname(dset.file.filename)

        for vspace, filename, ds_path, src_space in dset.virtual_sources():
            v_start, v_end, v_shape = sel_block(vspace)
            if (src_space.get_select_type() == h5py.h5s.SEL_ALL
                    and len(src_space.get_simple_extent_dims()) == 0):
                # HDF5 may not know the source's extent until it opens it. All of
                # it maps to the virtual block, so it's the same shape as that.
                s_end = tuple(end - start for start, end in zip(v_start, v_end))
                s_start, s_shape = (0,) * len(s_end), s_end
            else:
                s_start, s_end, s_shape = sel_block(src_space)

            # Dimensions after the first must be mapped in full
            if v_shape[1:] != s_shape[1:]:
                raise UnsupportedDataset("virtual mapping changes the entry shape")
            for start, end, length in zip(v_start[1:] + s_start[1:],
                                          v_end[1:] + s_end[1:],
                                          v_shape[1:] + s_shape[1:]):
                if start != 0 or end != length:
                    raise UnsupportedDataset("virtual mapping covers part of an entry")

            if (v_end[0] - v_start[0]) != (s_end[0] - s_start[0]):
                raise UnsupportedDataset("virtual mapping is not one-to-one")

            if filename == '.':
                # HDF5's name for the file holding the virtual dataset itself
                src_filename = dset.file.filename
            else:
                src_filename = osp.join(dirname, filename)

            self.maps.append((v_start[0], v_end[0], src_filename, ds_path, s_start[0]))

        self.maps.sort()
        self.starts = [m[0] for m in self.maps]


def get_decompressor(dset):
    # Checked first so uncompressed data can be read without the optional
    # decompressors installed.
    if dset.id.get_create_plist().get_nfilters() == 0:
        return None

    try:
        from .compression import dataset_decompressor
    except ImportError as e:
        raise UnsupportedDataset(f"can't load the decompressors ({e})")

    decompressor = dataset_decompressor(dset)
    if decompressor is None:
        raise UnsupportedDataset("no fast decompressor for these filters")

    return decompressor


class DatasetInfo:
    """Metadata for a non-virtual dataset, cached on the FileAccess because
    reading the chunk table is expensive.
    """
    def __init__(self, dset, ds_path, file, fd):
        # `dset` is file[ds_path], and `fd` is open on the file it's in, which
        # may be another one through an external link.
        if dset.dtype.hasobject or dset.dtype.kind not in 'biufc':
            raise UnsupportedDataset(f"dtype {dset.dtype} is not a plain number")
        if dset.chunks is not None and dset.chunks[1:] != dset.shape[1:]:
            raise UnsupportedDataset("chunks don't cover whole entries")

        self.filename = dset.file.filename
        self.dtype = dset.dtype
        self.shape = dset.shape
        self.entry_shape = dset.shape[1:]
        self.frame_bytes = self.dtype.itemsize * int(
            np.prod(self.entry_shape, dtype=np.intp))
        self.decompressor = get_decompressor(dset)

        if dset.chunks is None:
            # Unchunked datasets are treated as a single unfiltered chunk
            self.chunk_frames = max(1, dset.shape[0])
        else:
            self.chunk_frames = dset.chunks[0]
        self.chunk_nbytes = self.chunk_frames * self.frame_bytes

        # Each chunk's byte offset in the file, stored size and filter mask,
        # indexed by the number of the chunk along the first dimension. Offsets
        # are 0 until load() finds the chunk; those still 0 after that have no
        # data in the file. Zeroed arrays take no memory until they're written.
        n_chunks = -(-dset.shape[0] // self.chunk_frames)
        self.addrs = np.zeros(n_chunks, dtype=np.int64)
        self.sizes = np.zeros(n_chunks, dtype=np.int64)
        self.masks = np.zeros(n_chunks, dtype=np.int64)
        # Held to add chunks or to use them: the info is shared by every read
        # of this dataset, which can be on different threads (e.g. with Dask).
        self.lock = threading.Lock()

        self.tree = None
        if dset.chunks is None:
            offset = dset.id.get_offset()
            if offset is None:
                raise UnsupportedDataset("dataset has no data in the file")
            self._add_chunks([0], [offset], [self.chunk_nbytes], [0])
        else:
            try:
                self.tree = ChunkTree(fd, file, ds_path, dset)
            except UnsupportedDataset:
                # A newer kind of chunk index: have HDF5 read all of it now
                found = []
                dset.id.chunk_iter(lambda info: found.append(
                    (info.chunk_offset[0], info.byte_offset, info.size, info.filter_mask)
                ))
                if len(found) > 0:
                    self._add_chunks(*zip(*found))
            else:
                if self.tree.chunk_shape != dset.chunks:
                    raise UnsupportedDataset("chunk index doesn't match the dataset")

    def _add_chunks(self, starts, addrs, sizes, masks):
        # `starts` are the first entries of the chunks
        idx = np.asarray(starts, dtype=np.int64) // self.chunk_frames
        self.addrs[idx] = addrs
        self.sizes[idx] = sizes
        self.masks[idx] = masks

    def missing(self, first, stop):
        # True if we still have to look up some of the chunks holding entries
        # [first, stop)
        if self.tree is None:
            return False

        first_chunk = first // self.chunk_frames
        stop_chunk = -(-stop // self.chunk_frames)
        return not self.addrs[first_chunk:stop_chunk].all()

    def load(self, fd, first, stop, pool):
        # Look up the chunks holding entries [first, stop), unless we know
        # them already. `pool` is for reading the index, see
        # ChunkTree.read_nodes().
        with self.lock:
            if not self.missing(first, stop):
                return

            offsets, addrs, sizes, masks = self.tree.chunks(fd, first, stop, pool)
            self._add_chunks(offsets[:, 0], addrs, sizes, masks)


def band_index(roi, nrows):
    """Which rows of an entry to read for `roi`, and how to index them.

    Returns ``(first, stop, index)``: rows ``[first:stop]`` of each entry are
    read, and indexing those rows with `index` gives what the ROI asked for.
    """
    # Only a slice or integers as the first index say which rows are wanted
    rows = np.empty(0, dtype=np.intp)
    if len(roi) > 0:
        if isinstance(roi[0], slice) or np.asarray(roi[0]).dtype.kind in 'iu':
            rows = np.arange(nrows)[roi[0]]
    if rows.size == 0:
        # Nothing is selected, or it's something else (a boolean mask, an
        # Ellipsis): read whole entries and let numpy index them.
        return 0, nrows, roi

    first = int(rows.min())
    if isinstance(roi[0], slice):
        # The rows read start and end with selected ones
        index = slice(None, None, roi[0].step)
    else:
        index = rows - first
    return first, int(rows.max()) + 1, (index,) + roi[1:]


def noop_roi(roi, entry_shape):
    # Slices of step 1 that leave the shape as it was select everything
    for r in roi:
        if r is not Ellipsis and not (isinstance(r, slice) and r.step in (None, 1)):
            return False
    return roi_shape(entry_shape, roi) == entry_shape


def repeats(counts):
    # For counts of [2, 3], returns [0, 0, 1, 1, 1] and [0, 1, 0, 1, 2]: which
    # of the counts each repeat is for, and which repeat of it that is.
    of = np.repeat(np.arange(len(counts)), counts)
    return of, np.arange(len(of)) - np.repeat(np.cumsum(counts) - counts, counts)


def buffer(scratch, key, nbytes):
    # A byte buffer of exactly `nbytes`, re-used between jobs
    buf = scratch.get(key)
    if buf is None or buf.size < nbytes:
        buf = scratch[key] = np.empty(nbytes, dtype=np.uint8)

    return buf[:nbytes]


class DatasetReader:
    """Plans and does the reading of one dataset, with a particular ROI and
    output dtype.
    """
    def __init__(self, info, fd, roi, out_dtype):
        self.info = info
        self.fd = fd
        self.roi = roi
        # What to read: (first entry, destination index, count)
        self.ops = []

        # numpy wraps out of range values when converting where HDF5 clamps
        # them, so only do conversions that can't go out of range.
        if not np.can_cast(info.dtype, out_dtype, 'safe'):
            raise UnsupportedDataset(f"converting {info.dtype} to {out_dtype} "
                                     "may not match HDF5")

        # From unfiltered data we read a band of each entry: the rows the ROI
        # touches, in full, as rows are contiguous within an entry.
        if len(info.entry_shape) > 0:
            first, stop, self.band_index = band_index(roi, info.entry_shape[0])
            self.band_shape = (stop - first,) + info.entry_shape[1:]
        else:
            first = 0
            self.band_shape, self.band_index = (), roi
        row_bytes = info.dtype.itemsize * math.prod(info.entry_shape[1:])
        self.band_offset = first * row_bytes
        self.band_bytes = info.dtype.itemsize * math.prod(self.band_shape)

        # Whole entries with no ROI or conversion can be read straight into the
        # output array.
        self.whole_frame = (self.band_bytes == info.frame_bytes)
        self.direct = (self.whole_frame and out_dtype == info.dtype
                       and noop_roi(roi, info.entry_shape))

    # Planning: ---------------------------------------------------------------

    # A job is a (bound method, arguments) pair called as
    # method(scratch, out, *args). `scratch` holds one worker's buffers. Jobs
    # are worked out with arrays that have an element per chunk, because a
    # Python loop over the chunks took half as long as reading them.

    def jobs(self):
        # The jobs to do everything in self.ops, once the chunks they need
        # have been looked up.
        ops = np.array(self.ops, dtype=np.int64)
        with self.info.lock:
            if self.info.decompressor is None:
                return self._runs(ops)
            else:
                return self._spans(ops)

    def _pieces(self, ops):
        # Split the ops at chunk boundaries. Each piece wants `count` entries
        # from `first` within a chunk, to go to index `dest` and on. `chunk` is
        # the number of its chunk, the index into the info's chunk arrays.
        info = self.info
        cf = info.chunk_frames
        src, dest, count = ops[:, 0], ops[:, 1], ops[:, 2]
        first_chunk = src // cf
        op, nth = repeats((src + count - 1) // cf - first_chunk + 1)
        chunk = first_chunk[op] + nth
        if not info.addrs[chunk].all():
            # HDF5 would give the fill value here, we don't support that
            raise UnsupportedDataset("chunk is not allocated in the file")

        piece_src = np.maximum(src[op], chunk * cf)
        count = np.minimum(src[op] + count[op], (chunk + 1) * cf) - piece_src
        dest = dest[op] + (piece_src - src[op])
        return chunk, piece_src - (chunk * cf), count, dest

    def _runs(self, ops):
        # Jobs to read from an unfiltered dataset. Chunks are usually stored
        # back to back, so entries from several of them are fetched in one
        # read: otherwise data chunked an entry at a time costs a read per
        # entry. Long runs are split into reads of SPLIT_BYTES, so that big
        # chunks can be read by several threads.
        info = self.info
        chunk, first, count, dest = self._pieces(ops)
        if info.masks[chunk].any():
            raise UnsupportedDataset("filters skipped on an unfiltered dataset")

        offset = info.addrs[chunk] + (first * info.frame_bytes) + self.band_offset
        order = np.argsort(offset, kind='stable')
        offset, count, dest = offset[order], count[order], dest[order]

        if self.whole_frame:
            # Join pieces that carry on from the one before, both in the file
            # and in the output.
            joined = ((offset[1:] == offset[:-1] + (count[:-1] * info.frame_bytes))
                      & (dest[1:] == dest[:-1] + count[:-1]))
            run_first = np.flatnonzero(np.r_[True, ~joined])
            offset, dest = offset[run_first], dest[run_first]
            count = np.add.reduceat(count, run_first)
            max_per_read = max(1, SPLIT_BYTES // max(1, info.frame_bytes))
        else:
            # Only a band of each entry is read, and those aren't back to back
            max_per_read = 1

        read = self._read_direct if self.direct else self._read_band
        run, nth = repeats(-(-count // max_per_read))
        start = nth * max_per_read
        args = zip((offset[run] + (start * info.frame_bytes)).tolist(),
                   (dest[run] + start).tolist(),
                   np.minimum(max_per_read, count[run] - start).tolist())
        return [(read, a) for a in args]

    def _spans(self, ops):
        # Jobs to read from a compressed dataset. All of its ops are taken
        # together because they can need the same chunk. Each job reads a span
        # of chunks stored back to back and unpacks them (see _read_span).
        info = self.info
        cf = info.chunk_frames
        chunk, first, count, dest = self._pieces(ops)

        # By position in the file, which is what decides what can be read
        # together. Pieces of the same chunk end up next to each other.
        order = np.argsort(info.addrs[chunk], kind='stable')
        chunk, first, count, dest = chunk[order], first[order], count[order], dest[order]

        # Each chunk once (`chunks`, indices into the chunk arrays), with the
        # index of its first piece and how many pieces of it are wanted.
        chunk_piece = np.flatnonzero(np.r_[True, chunk[1:] != chunk[:-1]])
        n_wanted = np.diff(np.r_[chunk_piece, len(chunk)])
        chunks = chunk[chunk_piece]
        addr, size = info.addrs[chunks], info.sizes[chunks]

        # A chunk can be unpacked straight into the output if it's all wanted
        # in one piece, unless it extends past the end of the dataset.
        whole = ((n_wanted == 1) & (count[chunk_piece] == cf)
                 & ((chunks + 1) * cf <= info.shape[0]))
        if not self.direct:
            whole[:] = False

        # Spans are runs of chunks stored back to back, split where they cross
        # a multiple of SPLIT_BYTES from the start of the run. That bounds a
        # worker's buffer at SPLIT_BYTES plus a chunk.
        run_break = np.r_[True, addr[1:] != addr[:-1] + size[:-1]]
        run_addr = addr[np.flatnonzero(run_break)][np.cumsum(run_break) - 1]
        part = (addr - run_addr) // SPLIT_BYTES
        span_break = run_break | np.r_[False, part[1:] != part[:-1]]
        span = np.cumsum(span_break) - 1
        span_first = np.flatnonzero(span_break)
        span_last = np.r_[span_first[1:], len(chunks)] - 1
        span_addr = addr[span_first]
        span_bytes = addr[span_last] + size[span_last] - span_addr
        rel = addr - span_addr[span]

        # Rows for unpack_chunks(): (offset within the span, stored size, byte
        # offset in the output, unpacked size, flags). Whole chunks go straight
        # into the output array, which has the dataset's dtype then, and the
        # others each to the start of a buffer.
        table = np.stack([
            rel,
            size,
            np.where(whole, dest[chunk_piece] * info.frame_bytes, 0),
            np.full(len(chunks), info.chunk_nbytes, dtype=np.int64),
            info.decompressor.chunk_flags(info.masks[chunks]),
        ], axis=1).astype(np.int64, copy=False)
        # In span order, so each span's rows are a slice
        whole_table = table[whole]
        table_ends = np.cumsum(np.bincount(span[whole], minlength=len(span_first))).tolist()

        # Other chunks are unpacked one by one, copying out the pieces wanted:
        # {span: [(the chunk's row of the table, pieces)]}, with pieces of
        # (first entry in the chunk, count, destination index).
        others = {}
        if not whole.all():
            span_l = span.tolist()
            partial = np.repeat(~whole, n_wanted)
            pieces_of = np.repeat(np.arange(len(chunks)), n_wanted)[partial]
            last, pieces = None, None
            for i, f, n, d in zip(pieces_of.tolist(), first[partial].tolist(),
                                  count[partial].tolist(), dest[partial].tolist()):
                if i != last:
                    pieces = []
                    others.setdefault(span_l[i], []).append((table[i:i + 1], pieces))
                    last = i
                pieces.append((f, n, d))

        jobs = []
        table_start = 0
        for s, (offset, total) in enumerate(zip(span_addr.tolist(), span_bytes.tolist())):
            jobs.append((self._read_span, (
                offset, total, whole_table[table_start:table_ends[s]], others.get(s, [])
            )))
            table_start = table_ends[s]
        return jobs

    # Reading: ----------------------------------------------------------------

    def _pread(self, buf, offset):
        got = os.preadv(self.fd, [buf], offset)
        if got != buf.nbytes:
            raise EOFError(f"read {got} of {buf.nbytes} bytes at {offset} from "
                           f"{self.info.filename}")

    def _read_direct(self, scratch, out, offset, dest_first, count):
        dest = out[dest_first:dest_first + count]
        self._pread(dest.reshape(-1).view(np.uint8), offset)

    def _read_band(self, scratch, out, offset, dest_first, count):
        # `count` is 1 unless reading whole entries, since partial entries
        # aren't contiguous with each other.
        buf = buffer(scratch, 'band', count * self.band_bytes)
        self._pread(buf, offset)

        data = buf.view(self.info.dtype).reshape((count,) + self.band_shape)
        out[dest_first:dest_first + count] = data[(np.s_[:],) + self.band_index]

    def _read_span(self, scratch, out, offset, total, table, others):
        # Read chunks stored back to back in one go, then unpack them.
        #
        # `table` lists the chunks that land whole and unchanged in `out`, as
        # unpack_chunks() takes them. One call unpacks them all, because
        # threads taking the GIL back after every chunk only get about half of
        # what the CPUs can do.
        #
        # `others` are chunks only part of which is wanted, or that need
        # converting. Each has a table of its own, to unpack it into a buffer,
        # and the pieces to copy out of that: (first entry in the chunk, count,
        # destination index).
        info = self.info
        span = buffer(scratch, 'compressed', total)
        self._pread(span, offset)

        if len(table) > 0:
            info.decompressor.unpack_chunks(span, table, out.reshape(-1).view(np.uint8))

        for chunk_table, pieces in others:
            chunk = buffer(scratch, 'chunk', info.chunk_nbytes)
            info.decompressor.unpack_chunks(span, chunk_table, chunk)
            entries = chunk.view(info.dtype).reshape((info.chunk_frames,) + info.entry_shape)

            for first, count, dest in pieces:
                # These are whole entries, so the ROI applies as the caller wrote it
                out[dest:dest + count] = entries[first:first + count][(np.s_[:],) + self.roi]


# Planning: -------------------------------------------------------------------

class Planner:
    """Turns a list of :class:`ReadOp` into a list of jobs.

    All the HDF5 calls happen here, so running the jobs doesn't need HDF5.
    """
    def __init__(self, out_dtype, roi):
        self.out_dtype = out_dtype
        self.roi = roi
        # Opened for this read only: an fd kept for longer could be closed
        # elsewhere and its number reused for another file.
        self.fds = {}       # filename -> file descriptor
        self._files = {}    # filename -> h5py.File we opened and must close
        self._borrowed = {} # filename -> FileAccess whose file we may use
        self._readers = {}  # DatasetInfo -> DatasetReader

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        for file in self._files.values():
            file.close()
        for fd in self.fds.values():
            os.close(fd)

    def _file(self, filename):
        # Borrowed files are fetched each time because the open files limiter
        # may close them between ops.
        file_access = self._borrowed.get(filename)
        if file_access is not None:
            return file_access.file
        if filename in self._files:
            return self._files[filename]

        try:
            file = self._files[filename] = h5py.File(filename, 'r')
        except OSError as e:
            # HDF5 gives the fill value for a missing VDS source file
            raise UnsupportedDataset(f"can't open {filename} ({e})")
        return file

    def _dataset(self, filename, ds_path):
        try:
            return self._file(filename)[ds_path]
        except KeyError:
            raise UnsupportedDataset(f"{ds_path} not found in {filename}")

    def _fd(self, filename):
        fd = self.fds.get(filename)
        if fd is None:
            fd = self.fds[filename] = os.open(filename, os.O_RDONLY)

        return fd

    def _info(self, cache, filename, ds_path):
        # The DatasetInfo for a dataset, or VirtualInfo if it's a virtual one
        info = cache.get((filename, ds_path))
        if info is None:
            dset = self._dataset(filename, ds_path)
            if dset.is_virtual:
                info = VirtualInfo(dset)
            else:
                info = DatasetInfo(dset, ds_path, self._file(filename), self._fd(dset.file.filename))
            cache[(filename, ds_path)] = info

        return info

    def plan(self, ops):
        for op in ops:
            self._add_op(op)

        self._load_chunks()

        jobs = []
        for reader in self._readers.values():
            jobs += reader.jobs()
        return jobs

    def _load_chunks(self):
        # Look up where the chunks we need are, for all datasets at once: on
        # GPFS an index node that isn't cached takes ~8 ms to read, so this is
        # mostly waiting. Each dataset's index is walked once, over everything
        # from its first entry wanted to its last.
        todo = []  # (info, fd, first entry, stop)
        for reader in self._readers.values():
            first = min(src_first for src_first, _, _ in reader.ops)
            stop = max(src_first + count for src_first, _, count in reader.ops)
            if reader.info.missing(first, stop):
                todo.append((reader.info, reader.fd, first, stop))
        if len(todo) == 0:
            return

        def load(item):
            info, fd, first, stop = item
            info.load(fd, first, stop, node_pool)

        # One thread per dataset to walk down its tree, and a pool shared by
        # them all for reading nodes.
        with ThreadPoolExecutor(LOOKUP_THREADS) as node_pool, ThreadPoolExecutor(LOOKUP_DATASETS) as pool:
            list(pool.map(load, todo))

    def _add_op(self, op):
        if op.count == 0:
            return

        cache = op.file._direct_read_cache
        filename = op.file.filename
        self._borrowed.setdefault(filename, op.file)

        info = self._info(cache, filename, op.dataset_path)
        if isinstance(info, DatasetInfo):
            self._add(info, op.src_first, op.dest_first, op.count)
            return

        # A virtual dataset: follow its maps from the one holding the first
        # entry. They're sorted, so a gap means part of the run isn't mapped.
        cursor, end = op.src_first, op.src_first + op.count
        for i in range(max(0, bisect.bisect_right(info.starts, cursor) - 1), len(info.maps)):
            map_start, map_stop, map_file, map_path, map_src = info.maps[i]
            if not (map_start <= cursor < map_stop):
                break

            source = self._info(cache, map_file, map_path)
            if isinstance(source, VirtualInfo):
                raise UnsupportedDataset("virtual dataset points to another one")
            if source.entry_shape != info.entry_shape:
                # HDF5 allows this if the number of elements matches
                raise UnsupportedDataset("virtual source has a different entry shape")

            count = min(map_stop, end) - cursor
            self._add(source, map_src + (cursor - map_start),
                      op.dest_first + (cursor - op.src_first), count)

            cursor += count
            if cursor == end:
                return

        raise UnsupportedDataset("virtual dataset doesn't map all the data")

    def _add(self, info, src_first, dest_first, count):
        if src_first + count > info.shape[0]:
            raise UnsupportedDataset("read runs past the end of the dataset")

        reader = self._readers.get(info)
        if reader is None:
            reader = self._readers[info] = DatasetReader(info, self._fd(info.filename), self.roi, self.out_dtype)
        reader.ops.append((src_first, dest_first, count))


# Running the plan: -----------------------------------------------------------

def run_batch(jobs, out):
    scratch = {}
    for func, args in jobs:
        func(scratch, out, *args)


def run(jobs, out, threads):
    n_batches = min(threads, len(jobs))
    if n_batches <= 1:
        run_batch(jobs, out)
        return

    # Each thread gets an equal share of the jobs, in order
    batches = [jobs[len(jobs) * i // n_batches:len(jobs) * (i + 1) // n_batches]
               for i in range(n_batches)]
    with ThreadPoolExecutor(n_batches) as pool:
        results = [pool.submit(run_batch, batch, out) for batch in batches]
        for result in results:
            result.result()


def read_directly(out, ops, roi, threads):
    # We write into slices of the output array as raw bytes
    if not out.flags.c_contiguous:
        raise UnsupportedDataset("the output array is not C-contiguous")
    if out.dtype.hasobject:
        raise UnsupportedDataset(f"dtype {out.dtype} is not a plain number")

    with Planner(out.dtype, roi) as planner:
        jobs = planner.plan(ops)

        if threads is None:
            threads = default_num_threads(THREADS)

        read_debug("reading %.2f MB as %d jobs on %d threads",
                   out.nbytes / 1e6, len(jobs), min(threads, len(jobs)))
        run(jobs, out, threads)


def read(out, ops, roi=(), parallel=-1, threads=None):
    """Fill ``out`` from ``ops``, taking ``roi`` of each entry.

    ``parallel`` is how many threads to read the chunks with. 0 goes through h5py
    on this thread instead. -1 reads the chunks directly if these datasets allow
    it, and through h5py if they don't. A positive number insists on reading the
    chunks directly, raising :exc:`UnsupportedDataset` if that isn't possible.

    ``threads`` sets the number of threads for ``parallel=-1``, which otherwise
    picks it automatically.

    Returns True if we read the chunks ourselves, False if h5py did. Set
    ``EXTRA_DATA_DIRECT_READ_DEBUG=1`` to print which path was used.
    """
    if len(ops) == 0:
        return True

    if parallel != 0:
        if parallel > 0:
            threads = parallel

        try:
            read_directly(out, ops, roi, threads)
            return True
        except UnsupportedDataset as e:
            if parallel > 0:
                raise

            read_debug("h5py: %s", e)

    for op in ops:
        op.read_into(out[op.dest_slice], roi)

    return False
