"""Run the window tests without opening windows; pytest --show-windows opens
them."""

import os


def pytest_addoption(parser):
    parser.addoption("--show-windows", action="store_true")


def pytest_configure(config):
    # not setdefault: napari's pytest plugin is loaded before this file and
    # may have chosen a platform already
    if not config.getoption("--show-windows"):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
