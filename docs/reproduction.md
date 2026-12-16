# SoftwareX reproduction

The separate `bounded-audit-softwarex-companion-1.0.0.zip` artifact is attached
to the [v1.0.0 release](https://github.com/Felooo8/bounded-audit/releases/tag/v1.0.0). Its own README contains the installation and replay commands.

The companion contains software, configurations, aggregate study outputs and
text-free NLI scores. It excludes third-party answer/evidence text, reference
annotation exports, model weights and four parent-level annotation-derived tables.
The excluded tables can be regenerated locally after acquiring the pinned source
under its applicable terms. MIT applies to the project software, not the dataset.

The reproduction capsule preserves the exact core 0.2.0 source and wheel used for
V1--V3. Core 1.0.0 and 1.0.1 have identical library implementation; versioning the current API
as stable does not rewrite the recorded experimental dependency.

Reference mode replays the reference-verifier demonstration. Cached NLI mode
replays existing scores without loading a model or performing inference. Both
check the pinned dataset checksum and expected output hashes. Fresh NLI inference
is an optional, separately documented path requiring the exact local checkpoint.

After extracting the companion, verify it before installing:

```bash
python verify_release.py
```

Then follow `capsule/README.md`. Python 3.11 or newer is required. No paid API
or new model inference is needed for reference or cached reproduction.
