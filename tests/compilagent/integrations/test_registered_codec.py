"""A backend may register its own candidate codec (the strengthen-compilagent hook)."""

from __future__ import annotations

import pytest

from compilagent.integrations.archetype_harnesses import candidate_codec as cc


class _Codec:
    name = "custom"

    def extract(self, text):
        return text

    def propose_args(self, candidate, *, description):
        return {}

    def normalize(self, candidate):
        return candidate

    def rejection_feedback(self, error):
        return error

    def feedback_for_run_result(self, result):
        return ""

    def base_prompt(self, context):
        return ""


def test_registered_codec_wins_for_its_backend_only():
    cc.register_codec("my_backend", _Codec())
    try:
        assert cc.codec_for_context({"backend_id": "my_backend", "levers": []}).name == "custom"
        assert cc.codec_for_context({"backend_id": "other", "levers": []}).name == "source"
    finally:
        cc.unregister_codec("my_backend")
    assert cc.codec_for_context({"backend_id": "my_backend", "levers": []}).name == "source"


def test_incomplete_codec_is_refused():
    class Partial:
        name = "partial"

        def extract(self, text):
            return text

    with pytest.raises(TypeError, match="lacks"):
        cc.register_codec("my_backend", Partial())
