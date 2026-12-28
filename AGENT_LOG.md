# Agent log

I used Claude Code as the coding agent.

## Checkpoint 1

**Instruction.** Complete stage 1 from the brief, precisely: index each video once, then search it for each query.

**Check.** Before any model was run, the agent watched the clips as frame sheets and wrote down when each event is visible (`eval/labels.json`). It then scored four models against those times. With the default model, Q05 (the pedestrian "after the bus and bicycle are gone") returned a bus or bicycle frame at every sampling rate and crop tried. Changing only the wording moved the answer to whichever object was named.

**Decision.** Drop "after/before ..." clauses before ranking, which returns the pedestrian at 51 s. Do not claim that order is understood: it is not checked, and that is recorded in `NOTES.md`.

**Also caught.** The first run in a clean environment crashed on a missing package (Pillow) that the development environment happened to have. The code no longer needs it.
