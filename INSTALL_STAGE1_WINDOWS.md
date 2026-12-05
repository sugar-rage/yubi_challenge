# Merge Stage 1 into the existing Windows project

The archive is a Stage 1 overlay, not a replacement for the whole repository. It intentionally does not include `main.py`, the future agents, the simulator, or the future allocation/execution modules.

From `C:\Users\DELL\yubi-portfolio-manager`, after extracting the archive so that the `yubi_stage1` folder is inside the project root:

1. Back up the files Stage 1 replaces:

```powershell
Copy-Item .\src\config.py .\src\config.py.stage0.bak
Copy-Item .\src\models\client.py .\src\models\client.py.stage0.bak
Copy-Item .\src\models\portfolio.py .\src\models\portfolio.py.stage0.bak
```

2. Merge the Stage 1 folders into the existing project:

```powershell
Copy-Item .\yubi_stage1\src\* .\src\ -Recurse -Force
New-Item -ItemType Directory -Force .\config | Out-Null
Copy-Item .\yubi_stage1\config\* .\config\ -Recurse -Force
Copy-Item .\yubi_stage1\tests\* .\tests\ -Recurse -Force
Copy-Item .\yubi_stage1\requirements-stage1.txt .\
Copy-Item .\yubi_stage1\README_STAGE1.md .\
Copy-Item .\yubi_stage1\STAGE1_TEST_REPORT.md .\
```

3. Run the tests in the active virtual environment:

```powershell
python -m pip install -r .\requirements-stage1.txt
python -m pytest -q
```

The expected result for this Stage 1 package is `26 passed, 1 skipped`. The skipped test uses Hypothesis, which was unavailable in the offline build environment. The deterministic 100-case generated property-style test runs without Hypothesis.

Review `git diff` before committing. In particular, compare the backed-up `config.py`, `models/client.py`, and `models/portfolio.py` if they contained work not present in the Stage 1 package.
