# VLM-TrashProject agent rules

- Work starts from `develop/Phase-01` on `feature/<slug>`, `fix/<slug>`,
  `chores/<slug>`, `docs/<slug>`, `test/<slug>`, `refactor/<slug>`, or `perf/<slug>`.
- Never commit or push directly to `main` or `develop/Phase-01`.
- Integration: topic branch -> PR -> `develop/Phase-01`.
- Release: same-repository `develop/Phase-01` -> PR -> `main`, using a merge commit.
  Do not squash the long-lived develop branch into main.
- Check git status first; preserve unrelated changes. No force pushes to protected branches.
- Run `ruff check .`, `ruff format --check .`, `pytest`, and `python -m build` before PR.
- The sibling `trashProject` is an external baseline. Read its rules before inspecting it;
  do not modify or copy its production pipeline into this repository.
- Phase-01 outputs are research suggestions requiring human review. No automatic fines,
  fabricated plates, guessed identity, or changes to production confirmation/OCR.
- Use original unannotated video; record source SHA256, actual frame PTS, model revision,
  prompt, generation configuration, package versions and raw output.
- Labels require independent human review. Pipeline predictions and VLM answers are not truth.
- Keep cameras/source videos grouped when splitting; never tune on the locked test set.
- Missing evidence -> uncertain/null. A model's self-reported confidence is not accuracy.
- Downloads and GPU inference must be explicit commands. Unit CI must not download models,
  access private video, require CUDA, or use a self-hosted GPU runner for untrusted PR code.
- Never commit credentials, videos, local paths to case data, model weights or run artifacts.
- Document verification limits and update docs with each behavior change.
