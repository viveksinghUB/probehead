import os
import sys

sys.path.insert(0, os.path.dirname(__file__))


def pytest_configure(config):
    config.addinivalue_line("markers", "hf: downloads tiny configs/tokenizers from the Hugging Face Hub")
