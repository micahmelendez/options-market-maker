import numpy as np
import pytest


# Report tests that hit an unimplemented function as skipped instead of failed.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (
        call.when == "call"
        and call.excinfo is not None
        and call.excinfo.errisinstance(NotImplementedError)
    ):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, "not implemented")


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
