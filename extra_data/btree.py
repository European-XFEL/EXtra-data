# Reading HDF5 chunk indexes straight from the file.
#
# Through HDF5, finding a chunk is a B-tree descent of its own, and walking a
# whole index through h5py builds a Python object per chunk, all while holding
# h5py's global lock. Here the index nodes are read directly instead, one level
# of the tree at a time and in parallel, and each level is decoded with numpy.
# Only the subtrees holding the wanted entries are read.
#
# Only the version 1 B-tree index is handled: what files in HDF5's 1.8 format and
# older use, including EuXFEL's raw and proc files. Anything else raises
# UnsupportedDataset, so the caller can go through HDF5 instead.
import os

import h5py
import numpy as np

UNDEFINED = 2 ** 64 - 1  # HDF5's address for nothing

# Nodes are handed to a thread pool this many at a time. A node GPFS doesn't
# have cached takes ~8 ms to read, so the more being read at once the better.
NODES_PER_TASK = 4


class UnsupportedDataset(Exception):
    """Raised for a dataset we can't read ourselves."""


def read_bytes(fd, offset, size):
    data = os.pread(fd, size, offset)
    if len(data) != size:
        raise EOFError(f"read {len(data)} of {size} bytes at {offset}")
    return data


def uint(data, pos, size):
    return int.from_bytes(data[pos:pos + size], 'little')


def base_address(file):
    # Addresses in an h5py.File are relative to this: the end of the user
    # block, if it has one.
    fcpl = file.id.get_create_plist()
    if fcpl.get_sizes() != (8, 8):
        raise UnsupportedDataset("addresses or lengths aren't 8 bytes")
    return fcpl.get_userblock()


def header_messages(fd, base, addr):
    # Yields (type, body) for each message of the object header at `addr`,
    # following it into continuation blocks.
    # Long enough for the longest version 2 prefix, 34 bytes
    head = read_bytes(fd, base + addr, 48)
    if head[:4] == b'OHDR':
        # Version 2: optional fields after the flags, then the size of the first
        # block in 1-8 bytes. Messages can record their creation order.
        flags = head[5]
        pos = 6 + (16 if flags & 0x20 else 0) + (4 if flags & 0x10 else 0)
        n = 1 << (flags & 3)
        blocks = [(base + addr + pos + n, uint(head, pos, n))]
        msg_header = 6 if flags & 0x04 else 4
    elif head[0] == 1:
        # Version 1: a 16-byte prefix, then messages with 8-byte headers
        blocks = [(base + addr + 16, uint(head, 8, 4))]
        msg_header = 8
    else:
        raise UnsupportedDataset("unknown object header version")

    v2 = msg_header != 8
    while blocks:
        offset, size = blocks.pop(0)
        data = read_bytes(fd, offset, size)
        pos = 0
        if v2 and data[:4] == b'OCHK':
            # Continuation blocks have a signature and end with a checksum
            pos, size = 4, size - 4

        while pos + msg_header <= size:
            if v2:
                mtype, msize = data[pos], uint(data, pos + 1, 2)
            else:
                mtype, msize = uint(data, pos, 2), uint(data, pos + 2, 2)
            body = data[pos + msg_header:pos + msg_header + msize]
            pos += msg_header + msize

            if mtype == 0x10:  # Continuation
                blocks.append((base + uint(body, 0, 8), uint(body, 8, 8)))
            else:
                yield mtype, body


def header_address(file, path, dset):
    # The address of the object header of `dset`, which is file[path].
    #
    # A hard link to the dataset holds it, in the file the dataset is in: links
    # earlier on the path may lead to another file, but a hard link can't.
    # h5o.get_info() gives the address too, but it also gathers everything else
    # about the object, attributes included, which is much slower. dset.name
    # can't be used in place of the path, as through a soft link to an
    # external link it's a path in a different file than dset.file.
    root = h5py.h5g.open(file.id, b'/')  # .links doesn't keep its group open
    info = root.links.get_info(path.encode())
    if info.type == h5py.h5l.TYPE_HARD:
        return info.u

    return h5py.h5o.get_info(dset.id).addr


class ChunkTree:
    # The B-tree indexing the chunks of `dset`, which is file[path]. `fd` is
    # open on the file the dataset is in, which may be another one through an
    # external link. It isn't kept, since the file may be opened again before
    # the tree is next used.
    def __init__(self, fd, file, path, dset):
        self.base = base_address(dset.file)

        header_addr = header_address(file, path, dset)
        for mtype, layout in header_messages(fd, self.base, header_addr):
            if mtype == 0x08:  # Data layout
                break
        else:
            raise UnsupportedDataset("no data layout message")

        # Version 4 is HDF5 1.10's, with its other index types
        if layout[0] != 3:
            raise UnsupportedDataset(f"data layout message version {layout[0]}")
        if layout[1] != 2:
            raise UnsupportedDataset("dataset isn't chunked")

        # Chunk offsets have a dimension more than the dataset, which is always 0
        ndims = layout[2]
        self.root = uint(layout, 3, 8)
        self.chunk_shape = tuple(uint(layout, 11 + 4 * i, 4) for i in range(ndims - 1))
        self.key = np.dtype([
            ('size', '<u4'), ('filter_mask', '<u4'), ('offset', '<u8', (ndims,)),
        ])

        # A node holds up to 2K entries, with K = 32 unless the file sets it.
        # Nodes holding more are read again with room for them.
        self.set_capacity(64)

    def set_capacity(self, entries):
        # A node is a header, then (key, child address) pairs, then one last
        # key, which is read as part of an extra pair so that every key is in
        # the same array.
        entry = np.dtype([('key', self.key), ('child', '<u8')])
        self.node = np.dtype([
            ('signature', 'S4'), ('type', 'u1'), ('level', 'u1'), ('used', '<u2'),
            ('siblings', '<u8', (2,)), ('entries', entry, (entries + 1,)),
        ])
        self.capacity = entries

    def read_nodes(self, fd, addrs, pool=None):
        # `pool` is a thread pool to read the nodes on, which other trees can
        # be using at the same time. Without one they're read on this thread.
        nodes = np.empty(len(addrs), self.node)
        raw = nodes.view(np.uint8).reshape(len(addrs), self.node.itemsize)
        # Exactly the node, leaving out the child after the last key: the bytes
        # beyond a node belong to a data chunk, which may not be cached.
        size = self.node.itemsize - 8
        offsets = [self.base + a for a in addrs]

        def read(indices):
            for i in indices:
                got = os.preadv(fd, [raw[i, :size]], offsets[i])
                if got != size:
                    raise EOFError(f"read {got} of {size} bytes of a B-tree node")

        # Read in address order, the nodes look to GPFS like a sequential scan:
        # it reads the whole file ahead of them, data and all, and doesn't keep
        # what it read. A random order avoids that.
        order = np.random.permutation(len(addrs))
        if pool is None or len(addrs) <= NODES_PER_TASK:
            read(order.tolist())
        else:
            # Small tasks, so that the pool's threads all get some
            tasks = -(-len(addrs) // NODES_PER_TASK)
            list(pool.map(read, [o.tolist() for o in np.array_split(order, tasks)]))

        if (nodes['signature'] != b'TREE').any() or (nodes['type'] != 1).any():
            raise UnsupportedDataset("not a chunk B-tree node")
        return nodes

    def chunks(self, fd, first=0, stop=None, pool=None):
        # Finds the chunks holding entries [first, stop) along the first
        # dimension. Returns their offsets (n x the dataset's dimensions), byte
        # offsets in the file, stored sizes and filter masks, in order. `pool`
        # is passed on to read_nodes().
        if stop is None:
            stop = UNDEFINED
        # Chunks starting from `lo` up to `hi` along the first dimension
        lo, hi = first - first % self.chunk_shape[0], stop - 1

        addrs = [] if self.root == UNDEFINED else [self.root]
        leaves = np.empty(0, self.node['entries'].base)
        while addrs:
            nodes = self.read_nodes(fd, addrs, pool)
            if nodes['used'].max() > self.capacity:
                self.set_capacity(int(nodes['used'].max()))
                continue

            # The tree is balanced, so a level's nodes are all leaves or none are
            level = nodes['level'][0]
            if (nodes['level'] != level).any():
                raise UnsupportedDataset("B-tree nodes on one level have different levels")

            entries = nodes['entries']
            used = np.arange(self.capacity) < nodes['used'][:, None]
            starts = entries['key']['offset'][:, :, 0]

            if level == 0:
                # Each entry is a chunk, starting where its key says
                keep = used & (starts[:, :-1] >= lo) & (starts[:, :-1] <= hi)
                leaves = entries[:, :-1][keep]
                break

            # Child i holds the chunks starting from key i up to key i + 1. Both
            # ends are included, since chunks can share a start along the first
            # dimension if they divide up the others.
            keep = used & (starts[:, :-1] <= hi) & (starts[:, 1:] >= lo)
            addrs = entries['child'][:, :-1][keep].tolist()

        keys = leaves['key']
        return keys['offset'][:, :-1], leaves['child'] + self.base, keys['size'], keys['filter_mask']
