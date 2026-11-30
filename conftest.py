# Root conftest: ensures project root is on sys.path for `import multiplier`.


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running optimization tests")
