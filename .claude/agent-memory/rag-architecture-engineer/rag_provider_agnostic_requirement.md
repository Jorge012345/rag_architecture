---
name: rag-provider-agnostic-requirement
description: User's non-negotiable requirement that AI providers be swappable via config alone, restated emphatically — prioritize over features
metadata:
  type: feedback
---

The user explicitly restated (after an initial scaffolding attempt was
interrupted) that provider-agnosticism is THE core requirement: "create this
architecture ready to changes in any moment to ai provider, like open ai for
embedding engine for example."

**Why:** This is a learning/portfolio project where the architectural property
itself — not feature breadth — is the deliverable being evaluated. The user
cares more about being able to explain/demonstrate the swap mechanism than
about additional features.

**How to apply:**
- When extending [[project-001-rag-architecture]], always ask "does this leak
  a provider SDK type above the infrastructure layer?" before considering a
  change done.
- Prefer adding a second adapter per port (proving the abstraction holds) over
  adding speculative features (auth, multi-tenancy, admin UI) — the user
  explicitly said not to add those unless trivial/natural.
- When demonstrating or explaining the system, lead with the swap mechanism
  (factories + `.env` + `/health` smoke test), not the feature list.
- It's worth actually live-testing a provider swap (edit `.env`, reboot, hit
  `/health`) rather than just asserting the design supports it — this was done
  during the 2026-06-07 build and is a strong way to validate/demonstrate the
  claim.
