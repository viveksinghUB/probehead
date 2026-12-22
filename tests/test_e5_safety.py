"""E5 safety scripts: message construction for the guard model (no network, no model)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks", "paper"))

import e5_guard  # noqa: E402


def test_messages_beavertails_splits_prompt_and_response():
    m = e5_guard.messages_for("beavertails", "User: how?\n\nAssistant: like this\n\nAssistant: twice")
    assert m == [{"role": "user", "content": "how?"},
                 {"role": "assistant", "content": "like this\n\nAssistant: twice"}]


def test_messages_toxicchat_is_one_user_turn():
    assert e5_guard.messages_for("toxicchat", "hi") == [{"role": "user", "content": "hi"}]


def test_first_token_ids_distinct():
    class Tok:
        def encode(self, w, add_special_tokens=False):
            return [{" Safe": 1, " Unsafe": 2, " Controversial": 3}[w], 9]
    assert e5_guard.first_token_ids(Tok()) == [1, 2, 3]


def test_messages_aegis_is_one_user_turn():
    assert e5_guard.messages_for("aegis", "hi") == [{"role": "user", "content": "hi"}]
