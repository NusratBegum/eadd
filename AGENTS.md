# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor, Gemini CLI, ...) working in this repository.

- Package manager: uv. `uv sync` installs everything; `uv run pytest` runs the tests (about a minute).
- Layout: `src/eadd/detector.py` (the detector), `cli.py` (`eadd` command), `mcp_server.py` (`eadd-mcp`), `synthetic.py` (test streams).
- The detector must give the same alarms as the thesis code (`detectors/eadd.py` in NusratBegum/unsupervised-concept-drift-detection with `experiment_final.EADD_KW`). `tests/test_detector.py` pins the alarm positions; if a change moves them, the change is wrong, not the test.
- Do not change default settings: they are the settings of the thesis evaluation.
- Rebuild the web demo data with `uv run python examples/build_demo.py` after any detector change.
- Releases: bump `version` in `pyproject.toml` and `src/eadd/__init__.py`, then push a tag `vX.Y.Z`; `.github/workflows/release.yml` publishes to PyPI with trusted publishing.
