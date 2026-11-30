"""Fixtures shared by the whole suite."""
import pytest


@pytest.fixture(autouse=True)
def _run_in_an_empty_directory(tmp_path, monkeypatch):
    """Every test runs in an empty directory of its own.

    Many routines write their output to the working directory, and the
    mean-field loops read MF.pkl from it with load_mf=True (the default
    until 30 November 2026), so a file left there by another test, or one
    lying in the directory pytest was started from, could seed a loop and
    decide whether it converges.
    This happened: a test passed only when run from the repository root,
    because of a stale MF.pkl there (future_development/bug_audit_4.md).
    Paths to files of the repository are built from __file__, not from the
    working directory, so they are not affected."""
    monkeypatch.chdir(tmp_path)
