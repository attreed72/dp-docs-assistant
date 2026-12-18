import config
from rag import strip_think

def test_strip_think_removes_reasoning():
    assert strip_think("<think>checking\nsources</think>\nThe vault is isolated.") == "The vault is isolated."

def test_strip_think_leaves_plain_answers():
    assert strip_think("Just an answer") == "Just an answer"

def test_config_is_sane():
    assert 0 < config.CHUNK_OVERLAP < config.CHUNK_SIZE
    assert config.TOP_K >= 1