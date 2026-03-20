"""Tests for gcs_data module — path mapping, upload, download."""
import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

from gcs_data import local_to_gcs, gcs_to_local, PATH_MAPPINGS


class TestPathMapping(unittest.TestCase):
    def test_replay_local_to_gcs(self):
        local = "data/replays/abc-123/seed_0/replay_999.json"
        self.assertEqual(local_to_gcs(local), "replays/abc-123/seed_0/replay_999.json")

    def test_replay_gcs_to_local(self):
        gcs = "replays/abc-123/seed_0/replay_999.json"
        self.assertEqual(gcs_to_local(gcs), "data/replays/abc-123/seed_0/replay_999.json")

    def test_ground_truth_local_to_gcs(self):
        local = "data/ground_truth_cache.json"
        self.assertEqual(local_to_gcs(local), "ground_truth/ground_truth_cache.json")

    def test_config_local_to_gcs(self):
        local = "optimized_params_v2.json"
        self.assertEqual(local_to_gcs(local), "configs/optimized_params_v2.json")

    def test_config_gcs_to_local(self):
        gcs = "configs/family_bank.json"
        self.assertEqual(gcs_to_local(gcs), "family_bank.json")

    def test_runs_local_to_gcs(self):
        local = "data/runs/abc-123/seed_0.npy"
        self.assertEqual(local_to_gcs(local), "runs/abc-123/seed_0.npy")

    def test_autoresearch_local_to_gcs(self):
        local = "autoresearch/results.json"
        self.assertEqual(local_to_gcs(local), "autoresearch/results.json")


class TestUploadFile(unittest.TestCase):
    @patch("gcs_data._get_bucket")
    def test_upload_file_calls_blob_upload(self, mock_get_bucket):
        """upload_file should call blob.upload_from_filename with retry."""
        mock_blob = MagicMock()
        mock_get_bucket.return_value.blob.return_value = mock_blob

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            f.write(b'{"test": true}')
            tmp_path = f.name

        try:
            from gcs_data import upload_file, RETRY
            result = upload_file(tmp_path, "configs/test.json", metadata={"key": "val"})
            self.assertEqual(result, "configs/test.json")
            mock_blob.upload_from_filename.assert_called_once_with(tmp_path, retry=RETRY)
            self.assertEqual(mock_blob.metadata, {"key": "val"})
        finally:
            os.unlink(tmp_path)

    @patch("gcs_data._get_bucket")
    def test_upload_file_skips_missing(self, mock_get_bucket):
        """upload_file should return None for missing files."""
        from gcs_data import upload_file
        result = upload_file("/nonexistent/file.json", "test.json")
        self.assertIsNone(result)
        mock_get_bucket.return_value.blob.return_value.upload_from_filename.assert_not_called()


class TestDownloadFile(unittest.TestCase):
    @patch("gcs_data._get_bucket")
    def test_download_file_creates_parent_dirs(self, mock_get_bucket):
        """download_file should create parent directories."""
        mock_blob = MagicMock()
        mock_get_bucket.return_value.blob.return_value = mock_blob

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = os.path.join(tmpdir, "sub", "dir", "file.json")
            from gcs_data import download_file
            result = download_file("configs/test.json", local_path)
            self.assertEqual(result, local_path)
            self.assertTrue(os.path.isdir(os.path.join(tmpdir, "sub", "dir")))
            mock_blob.download_to_filename.assert_called_once()


class TestUploadReplays(unittest.TestCase):
    @patch("gcs_data.upload_file")
    def test_upload_replays_sets_metadata(self, mock_upload):
        """upload_replays should set round_id, seed_index, sim_seed metadata."""
        mock_upload.return_value = "replays/test-round/seed_0/replay_42.json"

        with tempfile.TemporaryDirectory() as tmpdir:
            round_id = "test-round-123"
            seed_dir = os.path.join(tmpdir, "seed_0")
            os.makedirs(seed_dir)
            with open(os.path.join(seed_dir, "replay_42.json"), "w") as f:
                json.dump({"test": True}, f)

            with patch("gcs_data.os.path.join", side_effect=os.path.join), \
                 patch("gcs_data.os.path.exists", return_value=True), \
                 patch("gcs_data.os.listdir") as mock_listdir, \
                 patch("gcs_data.os.path.isdir", return_value=True):
                mock_listdir.side_effect = [["seed_0"], ["replay_42.json"]]

                from gcs_data import upload_replays
                result = upload_replays(round_id)
                self.assertEqual(result["uploaded"], 1)
                self.assertEqual(result["failed"], 0)

                # Verify metadata was passed
                call_args = mock_upload.call_args
                metadata = call_args[1].get("metadata") or call_args[0][2]
                self.assertEqual(metadata["round_id"], round_id)
                self.assertEqual(metadata["sim_seed"], "42")


class TestListReplays(unittest.TestCase):
    @patch("gcs_data._get_client")
    def test_list_replays_filters_by_round(self, mock_get_client):
        """list_replays should query with round_id prefix."""
        mock_blob = MagicMock()
        mock_blob.name = "replays/abc-123/seed_0/replay_1.json"
        mock_blob.size = 1000
        mock_blob.updated = "2026-03-20"
        mock_blob.metadata = {"round_id": "abc-123"}

        client = MagicMock()
        mock_get_client.return_value = client
        client.list_blobs.return_value = [mock_blob]

        from gcs_data import list_replays
        results = list_replays(round_id="abc-123")
        client.list_blobs.assert_called_once()
        # Verify prefix includes round_id
        call_args = client.list_blobs.call_args
        self.assertIn("abc-123", call_args[1].get("prefix", call_args[0][1] if len(call_args[0]) > 1 else ""))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["name"], "replays/abc-123/seed_0/replay_1.json")


if __name__ == "__main__":
    unittest.main()
