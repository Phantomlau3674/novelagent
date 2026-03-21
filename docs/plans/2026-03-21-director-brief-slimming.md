# Director Brief Slimming Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make `brief` the single director contract and ensure `WriterPacket` is only a slim writer view, so early chapters stop inheriting duplicate bridge and legacy scene instructions.

**Architecture:** Keep the existing director pipeline and CLI, but shrink the data contract at the source. `DirectorMode` should stop emitting legacy writer-facing fields, `NovelSession` should compile runtime packets only from the slim brief fields, and regression tests should lock packet-only behavior and stale-bridge regression cases.

**Tech Stack:** Python 3.11+, unittest, existing `DirectorMode + NovelSession + ContextAssembler` pipeline.

---

### Task 1: Lock brief/runtime slimming behavior with tests

**Files:**
- Modify: `C:\docker\novelagent\.worktrees\director-brief-slim\test_director_mode_rebuild.py`

**Step 1: Write failing tests**
- Add a test asserting `DirectorMode._build_brief_payload()` does not emit writer-facing legacy fields such as `opening`, `cliffhanger`, `scene_plan`, `scene_question`, `scene_block`, `scene_turn`, `scene_aftertaste`.
- Add a test asserting `NovelSession._compile_runtime_brief_payload()` ignores those legacy fields even if present in a brief payload.

**Step 2: Run targeted tests to verify failure**
- Run: `python -m unittest test_director_mode_rebuild.DirectorModeRebuildTests`
- Expected: FAIL on new tests.

**Step 3: Commit later with implementation**

### Task 2: Slim brief output in director_mode

**Files:**
- Modify: `C:\docker\novelagent\.worktrees\director-brief-slim\src\skills\director_mode.py`

**Step 1: Implement minimal brief payload**
- Keep only the fields still needed by director/session:
  - chapter core
  - bridge contract
  - stage contract
  - reveal controls
  - voice anchor / style anchor
  - density requirements
- Remove legacy writer-facing duplicates from `_build_brief_payload()`.

**Step 2: Run targeted tests**
- Run: `python -m unittest test_director_mode_rebuild.DirectorModeRebuildTests`
- Expected: PASS on new brief-shape tests.

### Task 3: Make runtime packet compile only from slim brief fields

**Files:**
- Modify: `C:\docker\novelagent\.worktrees\director-brief-slim\src\skills_core.py`

**Step 1: Implement minimal runtime compile**
- Stop reading or depending on legacy fields for writer-facing packet generation.
- Ensure bridge and ending fields come only from outline/brief core contract.

**Step 2: Run targeted tests**
- Run: `python -m unittest test_director_mode_rebuild.DirectorModeRebuildTests`
- Expected: PASS on runtime packet tests.

### Task 4: Verify full regression suite

**Files:**
- Read/verify only

**Step 1: Run syntax and test checks**
- Run: `python -m py_compile src\skills\director_mode.py src\skills_core.py test_director_mode_rebuild.py`
- Run: `python -m unittest test_director_mode_rebuild.py`

**Step 2: Commit**
- `git add docs/plans/2026-03-21-director-brief-slimming.md test_director_mode_rebuild.py src/skills/director_mode.py src/skills_core.py .gitignore`
- `git commit -m "refactor(director): slim brief contract and runtime writer view"`
