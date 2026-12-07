# Development workflow

`main` is the current project baseline. It may contain clearly scoped research
stages before a whole spec is accepted; a merged implementation is not itself
evidence that its end-to-end or cross-scene acceptance criteria passed.

## Make and integrate changes

1. Start a short-lived feature or fix branch from the current `main`. Use a
   separate worktree when concurrent work needs isolation. Name the branch for
   its issue or concrete change, and keep its scope small enough to review.
2. Before implementation, identify the existing stage contracts and entrypoints.
   A new environment should adapt its image input to those contracts. If a
   separate experimental pipeline is necessary, label its scope and limits;
   do not present its result as a shared-pipeline acceptance run.
3. Keep source edits, review, tests, commits, merges, and pushes on the local
   Mac. For remote experiments, publish the reviewed local revision first and
   pull that revision in the assigned server workspace.
4. Before integration, run the relevant local tests and artifact checkers,
   inspect the diff, and record which claims have real model or replay evidence.
   State unavailable dependencies and unrun checks. Preserve failed attempts
   as evidence rather than describing them as passes.
5. Merge the reviewed branch into `main` and publish `main` promptly. Do not
   maintain a second long-lived integration branch. When independent work is
   still open, rebase or merge from the updated `main` before its next review.

## Finish a branch

- Confirm the work intended for `main` is reachable from `main`, or explicitly
  decide that a branch is an independent experiment. A patch-equivalent commit
  needs a content check; commit ancestry alone is not the whole review.
- Remove a completed branch's worktree after checking tracked, untracked, and
  ignored files for local outputs. Remove its local branch after confirming its
  content is integrated or intentionally retired. Never force-remove a dirty
  worktree to satisfy a cleanup target.
- Keep an experiment branch only while it has a named question, runnable entry,
  and a reason its unique code is not yet in `main`. Revisit it after the
  experiment; archive useful measurements and retire obsolete branches.
