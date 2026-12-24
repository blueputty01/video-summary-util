# Agent notes

## Version control: Jujutsu (jj)

This repository is managed with [Jujutsu](https://jj-vcs.github.io/jj/) (`jj`),
not plain Git. The `.git` directory is a colocated backend — do not drive the
repo with `git` commands.

- `jj` is installed at `/opt/homebrew/bin/jj` and may not be on `PATH`.
- Inspect state with `jj status` and `jj log`; the working copy is a commit
  (`@`) that is amended automatically as files change.
- There is no staging area. Do not run `git add`, `git commit`, or
  `git checkout`; use `jj describe`, `jj new`, `jj squash`, and `jj bookmark`.
- Do not create or move Git branches. Use `jj bookmark` for named refs.
- Never run `jj abandon`, `jj op restore`, or `jj undo` without explicit
  confirmation, since they discard work.
