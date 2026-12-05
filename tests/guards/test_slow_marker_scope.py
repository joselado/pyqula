import importlib.util
import pathlib

TESTS = pathlib.Path(__file__).resolve().parent.parent


def _qutecipy_conftest():
    """The conftest of the vendored qutecipy tests, loaded as a module"""
    path = TESTS/"qutecipy"/"conftest.py"
    spec = importlib.util.spec_from_file_location("qutecipy_conftest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Item:
    """The attributes of a pytest item that the hook uses"""
    def __init__(self, path, name):
        self.path = path
        self.name = name
        self.markers = []
    def add_marker(self, marker):
        self.markers.append(marker)
    def is_slow(self):
        return any(getattr(m, "name", None) == "slow" for m in self.markers)


class _Config:
    """A config whose hook records the deselected items"""
    def __init__(self):
        self.deselected = []
        self.hook = self
    def pytest_deselected(self, items):
        self.deselected += items


def test_the_qutecipy_conftest_marks_only_its_own_tests(monkeypatch):
    """The hook pytest_collection_modifyitems of a conftest receives every
    item of the session. The qutecipy conftest used to mark all of them
    slow, so that `pytest tests -m "not slow"` deselected the whole suite,
    and a plugin that skips slow tests skipped every test collected next to
    tests/qutecipy. By default it also deselects the vendored cases that are
    not in its KEEP list, and only those"""
    monkeypatch.delenv("PYQULA_FULL_SUITE", raising=False)
    kept = _Item(TESTS/"qutecipy"/"test_tensortrain.py", "test_compress_svd")
    dropped = _Item(TESTS/"qutecipy"/"test_tensortrain.py", "test_norm")
    outside = _Item(TESTS/"algebra"/"test_hamiltonian_algebra.py", "test_norm")
    items, config = [kept, dropped, outside], _Config()
    _qutecipy_conftest().pytest_collection_modifyitems(config, items)
    assert kept.is_slow() and dropped.is_slow()
    assert not outside.is_slow()
    assert items == [kept, outside] and config.deselected == [dropped]
