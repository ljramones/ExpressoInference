# Repository instructions

## Recoverable checkpoints for commissioned work

1. **Commit on a dedicated branch.** For each commission that changes repository files, use a dedicated branch for the work. Before handoff, review the diff, stage only the intended files and commit completed work. Preserve unrelated edits and other contributors’ work. Record the base, branch, commit and tree IDs, validation performed and outstanding issues. Read-only work needs no empty commit.

2. **Push a recoverable checkpoint when permitted.** Push the reviewed commit to its dedicated branch on the verified GitHub remote before declaring completion, even while architectural acceptance is pending. Keep unfinished or unaccepted work off default and release branches. A checkpoint grants no merge, release or deployment approval. Check destination visibility, newly reachable history, sensitive material and CI effects before pushing. Respect explicit no-commit or no-push instructions, private work, disabled remotes, protected workloads and repository rules. Do not bypass restrictions through another clone. If publication is restricted, preserve an authorized private recovery copy where possible and report what remains local, unverified or deferred.

3. **Verify recovery independently.** Read back the exact remote ref, fetch it into a fresh independent repository without local object sharing, and compare the fetched commit and root tree IDs with the intended local IDs. Verify that intended files can be restored and disclose any external payloads still required. Record the remote, ref, both IDs, verification time and result in the handoff. A successful push alone is insufficient. Report any mismatch or missing recovery evidence explicitly and withhold a verified-backup claim until resolved.
