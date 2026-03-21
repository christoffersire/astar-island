# tests/test_core_api.py
from unittest.mock import patch, MagicMock
from core.api import AstarAPI


def test_api_init_from_env():
    with patch.dict("os.environ", {"AINM_TOKEN": "test-token"}):
        api = AstarAPI()
        assert api.session.headers["Authorization"] == "Bearer test-token"


def test_api_init_explicit_token():
    api = AstarAPI(token="explicit-token")
    assert api.session.headers["Authorization"] == "Bearer explicit-token"


def test_simulate_params():
    api = AstarAPI(token="t")
    with patch.object(api.session, "post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: {"grid": []})
        api.simulate("round-1", 0, 5, 10, 15, 15)
        call_json = mock_post.call_args[1]["json"]
        assert call_json["round_id"] == "round-1"
        assert call_json["seed_index"] == 0
        assert call_json["viewport_x"] == 5
        assert call_json["viewport_y"] == 10
