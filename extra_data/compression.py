import threading
from copy import copy
from multiprocessing.pool import ThreadPool

import h5py
import numpy as np
from zlib_into import decompress_chunks, decompress_into, unshuffle

# Flags for each chunk passed to decompress_chunks()
INFLATE = 1
UNSHUFFLE = 2


def filter_ids(dset: h5py.Dataset):
    dcpl = dset.id.get_create_plist()
    return [dcpl.get_filter(i)[0] for i in range(dcpl.get_nfilters())]


class DeflateDecompressor:
    # Nothing to unshuffle
    itemsize = 0

    def __init__(self, deflate_filter_idx=0):
        self.deflate_filter_bit = 1 << deflate_filter_idx

    @classmethod
    def for_dataset(cls, dset: h5py.Dataset):
        filters = filter_ids(dset)
        if filters == [h5py.h5z.FILTER_DEFLATE]:
            return cls()
        if dset.dtype.itemsize == 1 and filters == [
            h5py.h5z.FILTER_SHUFFLE,
            h5py.h5z.FILTER_DEFLATE,
        ]:
            # The shuffle filter doesn't change single byte values, so we can
            # skip it.
            return cls(deflate_filter_idx=1)

        return None

    def clone(self):
        return copy(self)

    def chunk_flags(self, filter_masks):
        # What decompress_chunks() should do with chunks, from an array of
        # their filter masks
        return np.where(filter_masks & self.deflate_filter_bit, 0, INFLATE)

    def unpack_chunks(self, data, table, out):
        # Many chunks of `data` into `out` in one call, releasing the GIL once.
        # `table` has a row per chunk: (offset in data, stored size, byte
        # offset in out, unpacked size, chunk_flags()).
        decompress_chunks(data, table, out, self.itemsize)

    def apply_filters(self, data, filter_mask, out):
        if filter_mask & self.deflate_filter_bit:
            # The deflate filter is skipped, so just copy the data
            memoryview(out)[:] = data
        else:
            decompress_into(data, out)


class ShuffleDeflateDecompressor:
    def __init__(self, chunk_shape, dtype):
        self.chunk_shape = chunk_shape
        self.dtype = dtype
        chunk_nbytes = dtype.itemsize
        for l in chunk_shape:
            chunk_nbytes *= l
        # This will hold the decompressed data before unshuffling
        self.chunk_buf = np.zeros(chunk_nbytes, dtype=np.uint8)

    @classmethod
    def for_dataset(cls, dset: h5py.Dataset):
        if filter_ids(dset) == [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]:
            return cls(dset.chunks, dset.dtype)

        return None

    def clone(self):
        return type(self)(self.chunk_shape, self.dtype)

    @property
    def itemsize(self):
        return self.dtype.itemsize

    def chunk_flags(self, filter_masks):
        # What decompress_chunks() should do with chunks, from an array of
        # their filter masks. Bit 0 of a mask skips the shuffle filter, bit 1
        # skips deflate.
        return (np.where(filter_masks & 2, 0, INFLATE)
                | np.where(filter_masks & 1, 0, UNSHUFFLE))

    def unpack_chunks(self, data, table, out):
        # As DeflateDecompressor.unpack_chunks()
        decompress_chunks(data, table, out, self.itemsize)

    def apply_filters(self, data, filter_mask, out):
        if filter_mask & 2:
            # The deflate filter is skipped
            memoryview(self.chunk_buf)[:] = data
        else:
            decompress_into(data, self.chunk_buf)

        if filter_mask & 1:
            # The shuffle filter is skipped
            memoryview(out)[:] = self.chunk_buf
        else:
            unshuffle(self.chunk_buf, out, self.dtype.itemsize)


def dataset_decompressor(dset):
    for cls in [DeflateDecompressor, ShuffleDeflateDecompressor]:
        if (inst := cls.for_dataset(dset)) is not None:
            return inst

    return None


def multi_dataset_decompressor(dsets):
    if not dsets:
        return None

    chunk = dsets[0].chunks
    dtype = dsets[0]
    filters = filter_ids(dsets[0])
    for d in dsets[1:]:
        if d.chunks != chunk or d.dtype != dtype or filter_ids(d) != filters:
            return None  # Datasets are not consistent

    return dataset_decompressor(dsets[0])


def parallel_decompress_chunks(tasks, decompressor_proto, threads=16):
    tlocal = threading.local()

    def decompress_one(filter_mask, compdata, dest):
        try:
            decomp = tlocal.decompressor
        except AttributeError:
            tlocal.decompressor = decomp = decompressor_proto.clone()

        decomp.apply_filters(compdata, filter_mask, dest)

    def read_chunks(tasks):
        for dset_id, coord, dest in tasks:
            try:
                yield dset_id.read_direct_chunk(coord) + (dest,)
            except Exception:
                pass  # Chunk not allocated in file

    with ThreadPool(threads) as pool:
        pool.starmap(decompress_one, read_chunks(tasks))
