"""Offline checks for the verified dataset downloader."""

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import download


def response(payload, status=200, **headers):
    stream = BytesIO(payload)
    stream.status = status
    stream.headers = headers
    return stream


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "data"
        self.entry = dict(name="file.npz", id="public", bytes=6,
                          sha256=hashlib.sha256(b"abcdef").hexdigest())
        self.target = self.root / self.entry["name"]

    def test_release_has_distinct_ids_and_names(self):
        files = download.release()
        self.assertEqual(len(files), len({r["id"] for r in files}))
        self.assertEqual(len(files), len({r["name"] for r in files}))

    @patch.object(download, "urlopen")
    def test_offline_verification_and_local_mismatch_never_download(self, fetch):
        with self.assertRaises(FileNotFoundError):
            download.obtain(self.root, self.entry, verify_only=True)
        self.assertFalse(self.root.exists())
        self.root.mkdir()
        for value in (b"abc", b"abcdeg"):
            self.target.write_bytes(value)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                download.obtain(self.root, self.entry)
            self.assertEqual(self.target.read_bytes(), value)
        self.target.write_bytes(b"abcdef")
        download.obtain(self.root, self.entry, verify_only=True)
        download.obtain(self.root, self.entry)
        fetch.assert_not_called()

    def test_bad_download_never_installs_a_file(self):
        for stream in (response(b"abcdeg"), response(b"abcdefg"),
                       response(b"abcdef", **{"Content-Type": "text/html"}),
                       response(b"abc", 206, **{"Content-Range": "bytes 1-3/6"})):
            with patch.object(download, "urlopen", return_value=stream), self.assertRaises(ValueError):
                download.obtain(self.root, self.entry)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_interrupted_download_resumes_then_checks_the_complete_file(self):
        replies = [response(b"abc"), response(b"def", 206, **{"Content-Range": "bytes 3-5/6"})]
        with patch.object(download.time, "sleep"), \
                patch.object(download, "urlopen", side_effect=replies) as get:
            download.obtain(self.root, self.entry)
        self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.target.read_bytes(), b"abcdef")


if __name__ == "__main__":
    unittest.main()
