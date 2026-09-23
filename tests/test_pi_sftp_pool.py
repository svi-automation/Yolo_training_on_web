"""The camera SFTP pool must not let one stalled request block the rest.

A read that never returns (flaky Wi-Fi) used to hold its slot forever, so every Nth
request in the picker hung. connect() is faked; only the slot/lock logic is exercised.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from core import pi_sftp  # noqa: E402

CFG = {"host": "h", "port": 22, "user": "u", "password_enc": ""}


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.connects = 0

        def fake_connect(cfg):
            self.connects += 1
            client = mock.Mock()
            client.get_transport.return_value.is_active.return_value = True
            return client, object()

        patches = [mock.patch.object(pi_sftp, "connect", fake_connect),
                   mock.patch.object(pi_sftp, "IO_TIMEOUT", 0.3),
                   mock.patch.object(pi_sftp, "_pool", {})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.release = threading.Event()
        self.addCleanup(self.release.set)

    def _hog(self, key, n):
        def run():
            with pi_sftp.pooled(key, CFG):
                self.release.wait()
        for _ in range(n):
            threading.Thread(target=run, daemon=True).start()
        time.sleep(0.05)

    def test_stuck_slot_does_not_block_others(self):
        self._hog("a", 1)
        t = time.time()
        for _ in range(8):
            with pi_sftp.pooled("a", CFG):
                pass
        self.assertLess(time.time() - t, 0.2)

    def test_all_slots_stuck_times_out(self):
        self._hog("b", pi_sftp.POOL_SIZE)
        t = time.time()
        with self.assertRaises(TimeoutError):
            with pi_sftp.pooled("b", CFG):
                pass
        self.assertLess(time.time() - t, 1.0)

    def test_timeout_drops_connection_but_missing_file_keeps_it(self):
        with self.assertRaises(TimeoutError):
            with pi_sftp.pooled("c", CFG):
                raise TimeoutError()
        with pi_sftp.pooled("c", CFG):
            pass
        with self.assertRaises(FileNotFoundError):
            with pi_sftp.pooled("c", CFG):
                raise FileNotFoundError()
        with pi_sftp.pooled("c", CFG):
            pass
        self.assertEqual(self.connects, 2)


if __name__ == "__main__":
    unittest.main()
