import h5py
import numpy as np
from zlib_into import decompress_chunks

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

    def chunk_flags(self, filter_masks):
        # What decompress_chunks() should do with chunks, from an array of
        # their filter masks
        return np.where(filter_masks & self.deflate_filter_bit, 0, INFLATE)

    def unpack_chunks(self, data, table, out):
        # Many chunks of `data` into `out` in one call, releasing the GIL once.
        # `table` has a row per chunk: (offset in data, stored size, byte
        # offset in out, unpacked size, chunk_flags()).
        decompress_chunks(data, table, out, self.itemsize)


class ShuffleDeflateDecompressor(DeflateDecompressor):
    def __init__(self, itemsize):
        self.itemsize = itemsize

    @classmethod
    def for_dataset(cls, dset: h5py.Dataset):
        if filter_ids(dset) == [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]:
            return cls(dset.dtype.itemsize)

        return None

    def chunk_flags(self, filter_masks):
        # Bit 0 of a mask skips the shuffle filter, bit 1 skips deflate
        return (np.where(filter_masks & 2, 0, INFLATE)
                | np.where(filter_masks & 1, 0, UNSHUFFLE))


def dataset_decompressor(dset):
    for cls in [DeflateDecompressor, ShuffleDeflateDecompressor]:
        if (inst := cls.for_dataset(dset)) is not None:
            return inst

    return None
