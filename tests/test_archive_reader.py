"""Synthetic archive regressions; no tensor dependency or real files."""
import gzip
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import archive_reader as reader


class BoundedArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'fixture.nemo'

    def write(self,members):
        with tarfile.open(self.path,'w:gz',format=tarfile.PAX_FORMAT) as archive:
            for name,data,pax in members:
                entry=tarfile.TarInfo(name);entry.size=len(data);entry.pax_headers=pax
                archive.addfile(entry,io.BytesIO(data))

    def raw(self,data):
        self.path.write_bytes(gzip.compress(data))

    def good(self,extra=()):
        self.write([('./model_config.yaml',b'cfg',{}),('./model_weights.ckpt',b'weights',{}),*extra])

    def test_valid_regular_and_pax_metadata(self):
        self.write([('./model_config.yaml',b'cfg',{'mtime':'0.25'}),
                    ('./model_weights.ckpt',b'weights',{}),('metadata.txt',b'ignored',{})])
        self.assertEqual(reader._archive_fields(self.path),{
            'model_config.yaml':b'cfg','model_weights.ckpt':b'weights'})

    def test_duplicate_missing_and_traversal_no_extraction(self):
        self.write([('model_config.yaml',b'cfg',{}),('./model_config.yaml',b'duplicate',{})])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            reader._archive_fields(self.path)
        self.write([('model_config.yaml',b'cfg',{})])
        with self.assertRaisesRegex(ValueError,'missing'):
            reader._archive_fields(self.path)
        self.good([('../not-created',b'ignored',{})])
        self.assertEqual(reader._archive_fields(self.path)['model_weights.ckpt'],b'weights')
        self.assertFalse((self.path.parent.parent/'not-created').exists())

    def test_oversized_raw_extensions_before_payload(self):
        for kind in (tarfile.XHDTYPE,tarfile.XGLTYPE,tarfile.GNUTYPE_LONGNAME,tarfile.GNUTYPE_LONGLINK):
            with self.subTest(kind=kind):
                entry=tarfile.TarInfo('extension');entry.type,entry.size=kind,1025
                self.raw(entry.tobuf(format=tarfile.GNU_FORMAT))
                with patch.object(reader,'MAX_METADATA',1024):
                    with self.assertRaisesRegex(ValueError,'extension header'):
                        reader._archive_fields(self.path)

    def test_internal_metadata_counts_as_headers(self):
        self.write([('model_config.yaml',b'cfg',{'mtime':'0.25'}),
                    ('model_weights.ckpt',b'weights',{'mtime':'0.25'})])
        with patch.object(reader,'MAX_HEADERS',3):
            with self.assertRaisesRegex(ValueError,'Too many archive headers'):
                reader._archive_fields(self.path)

    def test_sparse_pax_and_gnu_rejected(self):
        for pax in ({'GNU.sparse.map':'0,1'},{'GNU.sparse.size':'100'},
                    {'GNU.sparse.major':'1','GNU.sparse.minor':'0'}):
            with self.subTest(pax=pax):
                self.write([('model_config.yaml',b'cfg',pax),('model_weights.ckpt',b'weights',{})])
                with self.assertRaisesRegex(ValueError,'Sparse'):
                    reader._archive_fields(self.path)
        entry=tarfile.TarInfo('sparse');entry.type=tarfile.GNUTYPE_SPARSE
        self.raw(entry.tobuf(format=tarfile.GNU_FORMAT))
        with self.assertRaisesRegex(ValueError,'Sparse'):
            reader._archive_fields(self.path)

    def test_skipped_member_and_pax_size_override(self):
        self.good([('ignored',b'x'*33,{})])
        with patch.object(reader,'MAX_SKIPPED',32):
            with self.assertRaisesRegex(ValueError,'oversized skipped'):
                reader._archive_fields(self.path)
        self.write([('model_config.yaml',b'cfg',{'size':'513'}),('model_weights.ckpt',b'weights',{})])
        with patch.object(reader,'MAX_CONFIG',512):
            with self.assertRaisesRegex(ValueError,'checkpoint member'):
                reader._archive_fields(self.path)

    def test_total_inflation_includes_skips_padding_and_tail(self):
        self.good([('a',b'a'*2048,{}),('b',b'b'*2048,{})])
        with patch.object(reader,'MAX_INFLATED',4096):
            with self.assertRaisesRegex(ValueError,'Decompressed'):
                reader._archive_fields(self.path)
        self.good()
        with self.path.open('ab') as output:output.write(gzip.compress(b'x'*4096))
        with patch.object(reader,'MAX_INFLATED',12*1024):
            with self.assertRaisesRegex(ValueError,'Decompressed'):
                reader._archive_fields(self.path)

    def test_compressed_size_and_nonregular_input(self):
        self.good()
        with patch.object(reader,'MAX_COMPRESSED',10):
            with self.assertRaisesRegex(ValueError,'compressed checkpoint file'):
                reader._archive_fields(self.path)
        if hasattr(os,'mkfifo') and hasattr(os,'O_NONBLOCK'):
            fifo=self.path.parent/'fifo';os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError,'compressed checkpoint file'):
                reader._archive_fields(fifo)

    def test_corrupt_gzip_trailer_and_read_budget(self):
        self.good()
        raw=bytearray(self.path.read_bytes());raw[-8]^=1;self.path.write_bytes(raw)
        with self.assertRaises(gzip.BadGzipFile):reader._archive_fields(self.path)
        bounded=reader._BoundedInflated(io.BytesIO(b'x'*5),4)
        with self.assertRaisesRegex(ValueError,'bounded read'):bounded.read(-1)
        self.assertEqual(bounded.read(4),b'xxxx')
        with self.assertRaisesRegex(ValueError,'Decompressed'):bounded.read(1)


if __name__=='__main__':unittest.main()
