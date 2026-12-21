"""Guard the paired test protocol independently of validation experiments."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import tul_heldout as protocol


class HeldoutTests(unittest.TestCase):
    def test_full_split_pair_only_fits_normalization_on_training_sessions(self):
        class Sessions:
            def __init__(self, part, archive, device, users, venues):
                self.part = part
                self.X_taus = [archive["gaps"]]

            def restrict_to_current_session(self):
                self.X_taus = [row[1:].copy() for row in self.X_taus]

            def __len__(self):
                return 1

        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            name, users, _, _ = protocol.ARCHIVES["wee"]
            np.savez(root / f"train_{name}.npz", gaps=[1., 0., 1., np.e**2])
            np.savez(root / f"test_{name}.npz", gaps=[2., 0., np.e**3, np.e**4])
            np.savez(root / f"category_{name}.npz", categories=np.eye(4))
            with patch.object(protocol, "preflight") as check, \
                    patch.object(protocol, "SessionBasedSequenceDataset", Sessions), \
                    patch.object(protocol, "trial", return_value={"mrr": .4}) as mock:
                rows = protocol.heldout(root, "wee")
            check.assert_called_once_with(root, "wee")
            self.assertEqual([r["tul_pool"] for r in rows], [False, True])
            self.assertEqual(mock.call_count, 2)
            for enabled, call in enumerate(mock.call_args_list):
                train, test, _, seed = call.args
                self.assertEqual((train.dataset.part, test.dataset.part, seed), ("train", "test", 97))
                self.assertEqual(call.kwargs, {"bits": True, "pool": bool(enabled)})
                self.assertFalse(rows[enabled]["calibration"])
                self.assertEqual(rows[enabled]["users"], users)
                np.testing.assert_allclose(test.dataset.X_taus[0], [0., np.sqrt(2), 3 / np.sqrt(2)])


if __name__ == "__main__":
    unittest.main()
