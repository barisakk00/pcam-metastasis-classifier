# Project instructions

When available locally, read `docs/project_instructions.md` and `docs/development_standards.md` before work.
Latest user instructions and these overrides take precedence over older instructions.

- Communicate in Turkish. Use English code, identifiers, paths, branch names, commit messages and release notes. Explicit exception: `ILERLEME.md` has a Turkish filename and Turkish content.
- Intended GitHub repository: `pcam-metastasis-classifier`.
- Exactly one notebook: `notebooks/pcam_metastasis_classifier.ipynb`. This later standard replaces the original three-notebook plan. Keep reusable logic in `src/pcam_classifier/`.
- The latest user request authorizes initial files and a simple notebook start beyond the old C01-only instruction. Continue step by step with the user. After setup, work one Cxx review unit at a time.
- Never commit without an explicit request to commit that unit. Do not stage automatically. Push, tags, PRs, releases and stable-release approval require explicit authorization.
- README: English then Turkish, matching facts and status. Place `[English](#english) | [Türkçe](#türkçe)` directly below the title.
- Use `ILERLEME.md` instead of `progress.md`. Keep it completely empty for now, as explicitly requested. Do not add setup notes or documentation housekeeping. Once actual development milestones are completed, record version, beta/stable status, actual commit IDs/messages, added features, completed stages, verified results, limitations and next goals in Turkish.
- Semantic Versioning: all releases before stable `v1.0.0` must be beta prereleases. Do not tag every commit.
- Preserve official train/validation/test splits. Validation is for model/parameter selection; test is only for final evaluation. Never merge and randomly repartition data.
- Patch-level education/research only; never patient diagnosis or clinical suitability. State these limits in documentation and future prediction outputs.
- Before large data/weight downloads report size and disk needs. Keep data, weights, environments and secrets out of Git.
- No comments or explanatory docstrings in first-party code, including notebook code cells. Teach through Markdown. At task end scan changed code for comments and confirm one notebook.
- Inspect instructions, files, Git status, branch, remotes, history and tags before changes. Preserve user changes. Never operate on the unrelated parent home-directory repository.
- MIT applies to original code only. PCam data is separately CC0. Check new third-party asset licenses.
- Finish with changes, validation, branch/commit proposal, version/tag decision, README/license status, remote-operation status and next step.

- `docs/` and all its contents are private local material. Keep `/docs/` ignored; never stage, commit or push it, and do not copy its contents into public files. Before any future push, verify no `docs/` paths are tracked or staged.
- Do not create or maintain `CHANGELOG.md`; the user explicitly removed this requirement.

- Keep notebook code simple and suitable for a student learning step by step. Use `ornek.ipynb` as a style reference only: short cells, direct variable outputs, no unnecessary abstractions or defensive checks.
- Put all notebook imports in one block at the beginning. Avoid verbose environment reports, kernel guards, redundant print/OK messages and disposable tensor demonstrations. Keep checks that are actually needed for data integrity and correct model evaluation.
- `ornek.ipynb` is a private local style reference, not an additional project notebook. Preserve it unchanged, do not execute or publish it, and keep it ignored by Git.

- Store PCam files by split under `data/raw/train/`, `data/raw/validation/` and `data/raw/test/`. Preserve official filenames and `train`/`valid`/`test` result keys; the official `valid` split maps to the `validation/` folder. Preserve and reuse old flat-layout files and partial downloads without overwriting conflicting destinations.


- Keep the notebook compact: one import block, data path, download call and verification summary. Download, retry, checksum, extraction and detailed verification functions belong in `src/pcam_classifier/download.py` rather than duplicated notebook definitions. This latest user preference replaces the earlier request for full function listings. Continue ongoing downloads while editing notebook presentation. Use a clean kernel after module changes, resume validated chunks and preserve untrusted old partials as `.invalid` files.
