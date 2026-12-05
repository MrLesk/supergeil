# Working on Supergeil

## Shared main branch

- Anastasiia also works on `origin/main`. At the start of each task, check the branch and local changes with `git status --short --branch`. On local `main`, run `git fetch origin main` and `git pull --ff-only origin main` before editing.
- If local and remote `main` have both advanced, review the incoming changes and rebase unpublished local commits onto `origin/main`. Preserve collaborators' commits and any work in progress in the checkout.
- Commit the files for the current task and push directly to `main` promptly. Use a pull request only if Alex asks for one.
- Fetch again just before pushing. If new commits have arrived, integrate them and recheck the affected work. Use a normal `git push origin main`. If another push lands first, repeat the sync.
- After pushing, fetch and check `git rev-list --left-right --count HEAD...origin/main`. Two zeros confirm that local and remote `main` point to the same commit.

## Communication with Alex

- Use clear B2-level English when speaking with Alex.
- Prefer common words and short, direct sentences.
- Explain specialized terms the first time they are used.
- Avoid idioms, uncommon metaphors, and dense jargon unless they are necessary.
- Keep the full technical meaning. Make complex ideas easier to understand instead of removing important detail.
