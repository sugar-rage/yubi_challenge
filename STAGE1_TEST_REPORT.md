# Stage 1 Test Report

Executed in the build container on Python 3.13.5 with Pydantic 2.13.5, PyYAML 6.0.3, and pytest 9.0.2.

Commands:

```text
python -m compileall -q src tests
python -m pytest -q
```

Result:

```text
26 passed, 1 skipped
```

The skipped test is the optional Hypothesis property test. Hypothesis could not be installed because the build container had no network access. A deterministic 100-case randomized property-style test ran successfully instead.

The archive was extracted into a clean verification directory and the test suite was run again with the same result. The user's Windows environment was not available to this build, so Python 3.14 execution on that machine remains to be verified locally.
