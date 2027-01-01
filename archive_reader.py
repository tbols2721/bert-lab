"""Bounded, non-extracting reader for trusted local compressed tar checkpoints.

This module intentionally uses only the standard library so archive regressions
run in hosted CI even when tensor dependencies are not installed.
"""
import gzip
import os
import stat
import tarfile

MAX_CONFIG = 64 * 1024
MAX_WEIGHTS = 1024 * 1024 * 1024
MAX_METADATA = 64 * 1024
MAX_SKIPPED = 16 * 1024 * 1024
MAX_INFLATED = MAX_WEIGHTS + 32 * 1024 * 1024
MAX_COMPRESSED = MAX_INFLATED
MAX_HEADERS = 64
_BLOCK = 64 * 1024


class _BoundedInflated:
    """Count actual bytes from gzip, including tar headers, padding and tail."""
    def __init__(self, stream, limit):
        self.stream = stream
        self.remaining = limit

    def read(self, size):
        # tarfile's streaming adapter requests fixed-size chunks. Refuse an
        # unexpected unbounded read rather than letting gzip allocate freely.
        if type(size) is not int or size < 0:
            raise ValueError('Archive reader requires a bounded read.')
        data = self.stream.read(min(size, self.remaining + 1, _BLOCK))
        if len(data) > self.remaining:
            raise ValueError('Decompressed checkpoint archive exceeds the supported size.')
        self.remaining -= len(data)
        return data


class _BoundedTarInfo(tarfile.TarInfo):
    """Reject oversized raw extension headers before tarfile reads them.

    tarfile processes PAX/GNU headers internally, before iteration yields a
    member. The subclass hook is exercised by standard-library tests, including
    nested extensions and sparse metadata, to catch runtime compatibility drift.
    """
    def _proc_member(self, package):
        count = getattr(package, '_bert_header_count', 0) + 1
        if count > MAX_HEADERS:
            raise ValueError('Too many archive headers.')
        package._bert_header_count = count
        if self.size < 0 or self.size > MAX_WEIGHTS:
            raise ValueError('Archive member exceeds the supported size.')
        if self.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
                         tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK):
            if not 0 < self.size <= MAX_METADATA:
                raise ValueError('Archive extension header exceeds the supported size.')
        if self.type == tarfile.GNUTYPE_SPARSE:
            raise ValueError('Sparse checkpoint archives are unsupported.')
        return super()._proc_member(package)

    # PAX sparse variants can introduce additional internal parsing/read paths.
    def _proc_gnusparse_00(self, *args):
        raise ValueError('Sparse checkpoint archives are unsupported.')

    def _proc_gnusparse_01(self, *args):
        raise ValueError('Sparse checkpoint archives are unsupported.')

    def _proc_gnusparse_10(self, *args):
        raise ValueError('Sparse checkpoint archives are unsupported.')


def _archive_fields(archive):
    """Read exactly two required regular members. Never extract filesystem paths."""
    values = {}
    bounds = {'model_config.yaml': MAX_CONFIG, 'model_weights.ckpt': MAX_WEIGHTS}
    descriptor = os.open(archive, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(descriptor, 'rb') as raw:
        metadata = os.fstat(raw.fileno())
        if not stat.S_ISREG(metadata.st_mode) or not 0 < metadata.st_size <= MAX_COMPRESSED:
            raise ValueError('Expected a bounded compressed checkpoint file.')
        with gzip.GzipFile(fileobj=raw, mode='rb') as compressed:
            bounded = _BoundedInflated(compressed, MAX_INFLATED)
            with tarfile.open(fileobj=bounded, mode='r|', tarinfo=_BoundedTarInfo) as package:
                for entry in package:
                    if entry.sparse is not None or entry.size < 0:
                        raise ValueError('Sparse or invalid checkpoint member.')
                    name = entry.name.removeprefix('./')
                    if name not in bounds:
                        # Unknown regular files or directories are not interpreted.
                        # No links, devices or other special members are needed.
                        if (not (entry.isreg() or entry.isdir()) or entry.size > MAX_SKIPPED
                                or (entry.isdir() and entry.size != 0)):
                            raise ValueError('Unsupported or oversized skipped archive member.')
                        continue
                    if name in values or not entry.isreg() or not 0 < entry.size <= bounds[name]:
                        raise ValueError('Invalid or duplicate checkpoint member.')
                    with package.extractfile(entry) as stream:
                        payload = stream.read(entry.size)
                    if len(payload) != entry.size:
                        raise ValueError('Truncated checkpoint member.')
                    values[name] = payload
            # The tar parser stops at an end marker; verify the gzip trailer and
            # count any remaining inflated bytes, including concatenated streams.
            while bounded.read(_BLOCK):
                pass
    if set(values) != set(bounds):
        raise ValueError('Required checkpoint members are missing.')
    return values
