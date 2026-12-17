# Changelog

## 1.0.3

- Fix the notebook's release-wheel checksum, which did not match the published
  1.0.2 wheel. The release wheel is now built reproducibly (SOURCE_DATE_EPOCH).
- README: version-independent wording, installation directly from GitHub and
  consistent "representation sensitivity" terminology.
- No library implementation, API, transformation contract or benchmark output
  changes from 1.0.2.

## 1.0.2

- Rename the licence file to LICENSE.txt. No library implementation, API,
  transformation contract or benchmark output changes from 1.0.1.

## 1.0.1

- Add a synthetic tutorial (docs/tutorial.md), a runnable example and a notebook
  on comparing audit policies and testing representation sensitivity.
- Expand the README. No library implementation, API, transformation contract
  or benchmark output changes from 1.0.0.

## 1.0.0

- Establish the existing typed Python API and CLI as the stable 1.x interface.
- Add software citation metadata and package repository links.
- Document the separate SoftwareX reproduction companion and its data restrictions.
- Preserve all library implementation, transformation contracts, budget behavior
  and benchmark outputs from 0.2.0. This release adds no model calls or datasets.

## 0.2.0

- Initial public release with audit policies, verifiers, transformations, JSONL,
  CLI, synthetic validation and optional Inspect AI integration.
