import tempfile
import unittest
from pathlib import Path

from metamorph.evaluation.sawyer_asset import (
    ORIGINAL_SHA256,
    PATCHED_SHA256,
    PATCHES,
    inspect_sawyer_asset,
    patch_sawyer_asset,
    sha256_bytes,
)


class SawyerAssetPatchTest(unittest.TestCase):
    def test_installed_local_asset_is_verified(self):
        inspection = inspect_sawyer_asset()
        self.assertEqual(inspection["state"], "patched")
        self.assertEqual(inspection["sha256"], PATCHED_SHA256)

    def test_patch_is_idempotent_for_verified_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(inspect_sawyer_asset()["path"])
            original_content = source.read_bytes()
            for original, patched in PATCHES:
                original_content = original_content.replace(patched, original, 1)
            self.assertEqual(sha256_bytes(original_content), ORIGINAL_SHA256)
            asset_path = Path(directory) / "robot.xml"
            asset_path.write_bytes(original_content)

            first = patch_sawyer_asset(asset_path)
            second = patch_sawyer_asset(asset_path)

            self.assertTrue(first["modified"])
            self.assertFalse(second["modified"])
            self.assertEqual(second["sha256"], PATCHED_SHA256)


if __name__ == "__main__":
    unittest.main()
