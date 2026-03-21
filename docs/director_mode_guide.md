# Director Mode Guide

## Purpose

Director mode is the serialized-novel production path for `novelagent`.

Use it when you need to:

- rebuild chapter briefs and runtime packets
- write chapters against a locked outline
- reject non-canon drafts instead of letting them pollute summaries
- keep style cleanup narrow and controlled

Director mode is now in **production freeze**:

- one truth source for chapter boundaries: `outline`
- one full planning document: `WritingBrief`
- one writer-facing runtime view: `WriterPacket`
- one acceptance path: `hard gate -> accepted/rejected`

Do not add parallel bridge layers, duplicate runtime notes, or whole-chapter rewrite passes.

## Canonical Flow

The canonical path is:

`outline/profile -> brief -> writer_view -> segment draft -> hard gate -> accepted/rejected`

Definitions:

- `outline/profile`: project truth source
- `brief`: full director judgment for the chapter
- `writer_view` / `WriterPacket`: minimal writer-facing packet compiled from the brief
- `segment draft`: elastic chapter drafting in a few writing units
- `hard gate`: outline boundary, reveal, stage, continuity blocking checks
- `accepted/rejected`: only accepted content may update canon summaries and memory

## What Stays

Keep these layers:

- `outline`
- `director_profile`
- `WritingBrief`
- `WriterPacket`
- elastic segment drafting
- hard gate
- accepted/rejected status
- continuity/memory fed only by accepted canon

## What Is Frozen

Do not add new parallel systems for:

- opening bridge
- chapter shape naming
- scene-plan prompts
- legacy recap blocks
- whole-chapter post-polish rewrites

Bridge stays single-source:

- current chapter end hook comes from current outline `cliffhanger`
- opening bridge comes from previous outline `cliffhanger`

## Writer Rules

Writer sees only `WriterPacket`.

That packet should stay slim:

- chapter title
- chapter mission
- chapter boundary
- minimal bridge contract
- segment plan
- required details
- current voice reminders
- ending hook
- stage contract
- draft mode

Writer should not directly receive:

- raw previous chapter tail
- raw recent summaries
- full brief
- extra opening bridge prose
- legacy scene plan scaffolding

## Style Rules

Project style for `wenming_zhilun_001` is frozen to:

- follow outline first
- less explanation
- fewer em dashes
- fewer weak metaphors
- fewer `不是X，而是Y`
- more protagonist action
- more plain narration
- more scene-bearing objects, logs, permissions, obstacles

Cleanup is narrow:

- allowed: selective humanness cleanup for em dashes, weak metaphors, repeated contrast formulas
- not allowed: broad whole-chapter rewrite that changes structure or plot

## Acceptance Rules

Only two outcomes exist:

- `accepted`
- `rejected`

Rejected drafts:

- must go to `reviews/rejected/`
- must not update `summaries/`
- must not update `continuity_ledger.json`
- must not update memory as canon

## Commands

```bash
python -m src.skills.director_mode <novel_id> collect-context <chapter_number>
python -m src.skills.director_mode <novel_id> build-outline-discussion <start> <end>
python -m src.skills.director_mode <novel_id> rebuild-brief <chapter_number>
python -m src.skills.director_mode <novel_id> rebuild-briefs <start> <end>
python -m src.skills.director_mode <novel_id> generation-readiness <chapter_number>
python -m src.skills.director_mode <novel_id> write-with-brief <chapter_number>
```

## Production Use

For the next 20 chapters, treat Director mode as **production software**, not an R&D sandbox.

Allowed changes during production:

- real bug fixes
- boundary / acceptance fixes
- word-count thickness tuning
- narrow style-threshold tuning

Disallowed changes during production:

- new orchestration layers
- new parallel agent roles for the same job
- new duplicate packet fields
- new fallback truth sources

If a chapter fails, fix the chapter or a real bug.
Do not redesign Director mode in the middle of chapter production.
