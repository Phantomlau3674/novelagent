# Director Production Freeze Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** Lock Director mode into a production-safe writing path for the next 20 chapters.

**Architecture:** Keep one canonical chain: outline/profile -> brief -> writer_view -> hard gate -> accepted/rejected. Remove duplicate runtime meaning, keep only narrow cleanup, and freeze behavior so chapter production can begin without constant framework churn.

**Tech Stack:** Python 3.11+, `src/skills_core.py`, `src/context_assembler.py`, `src/skills/director_mode.py`, project prompts, unittest.

---

## Lock Targets

- `outline` remains the only chapter-boundary truth source
- `WritingBrief` remains the only full director document
- `WriterPacket` remains the only writer-facing runtime packet
- `audit_only` remains the default postprocess mode for director path
- selective humanness cleanup is the only allowed rewrite pass in director production mode

## Production Freeze Rules

Keep:

- outline/profile
- brief compilation
- slim writer packet
- elastic segment drafting
- hard gate
- accepted/rejected canon hygiene

Freeze:

- new runtime aliases
- new bridge variants
- new whole-chapter cleanup passes
- new legacy fallback sources

## Verification Targets

- writer only sees `WriterPacket`
- rejected drafts do not poison canon
- chapter 1 can be drafted on the locked path
- humanness cleanup can selectively reduce em dash / metaphor drift without changing plot
- unit suite stays green

## Merge Scope

Commit and merge only:

- code under `src/` used by director path
- project prompts used by director path
- tests
- director guide / plan docs

Do not merge generated novel artifacts, local SQLite state, local app config, or scratch outputs.
