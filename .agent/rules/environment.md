---
trigger: always_on
---

# Python Environment Rule
- **Virtual Environment:** Always use the venv located at `/home/vscode/.venv`.
- **Execution:** All terminal commands (`python`, `pip`, `pytest`, `poetry`) must be run using the executables found in `/home/vscode/.venv/bin`.
- **Activation:** Do not ask for the venv path. Assume it is active for every task.