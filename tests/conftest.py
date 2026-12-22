"""The expected numbers of the tests are worked out for the CPU. On a machine with a GPU (an NVIDIA card, a Mac) the tools
would choose it and give the same numbers to fewer digits, so the tests keep to the CPU unless MEDGEMMA_TOOLS_DEVICE says
otherwise. The tests against the real model (test_real_model.py) are left to choose: they need the GPU."""
import os

import pytest


@pytest.fixture(autouse=True)
def on_the_cpu(request, monkeypatch):
    if request.module.__name__ != 'test_real_model' and 'MEDGEMMA_TOOLS_DEVICE' not in os.environ:
        monkeypatch.setenv('MEDGEMMA_TOOLS_DEVICE', 'cpu')


@pytest.fixture(autouse=True)
def no_proxy_for_this_machine(monkeypatch):
    """The tests ask servers they start themselves, and a proxy of the network could not reach those. What the package does with a proxy
    has tests of its own, which take this back."""
    for name in ('no_proxy', 'NO_PROXY'):
        monkeypatch.setenv(name, '127.0.0.1,localhost')
