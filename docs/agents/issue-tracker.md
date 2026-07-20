# Issue tracker: GitHub

Issues and PRDs for this repo live as GitHub issues in `Karlzzb/HypoArgus`. Use the `gh` CLI for all operations.

## Conventions

- **Create an issue**: `gh issue create -R Karlzzb/HypoArgus --title "..." --body "..."`. Use a heredoc for multi-line bodies.
- **Read an issue**: `gh issue view <number> -R Karlzzb/HypoArgus --comments`, filtering comments by `jq` and also fetching labels.
- **List issues**: `gh issue list -R Karlzzb/HypoArgus --state open --json number,title,body,labels,comments --jq '[.[] | {number, title, body, labels: [.labels[].name], comments: [.comments[].body]}]'` with appropriate `--label` and `--state` filters.
- **Comment on an issue**: `gh issue comment <number> -R Karlzzb/HypoArgus --body "..."`
- **Apply / remove labels**: `gh issue edit <number> -R Karlzzb/HypoArgus --add-label "..."` / `--remove-label "..."`
- **Close**: `gh issue close <number> -R Karlzzb/HypoArgus --comment "..."`

Always pass `-R Karlzzb/HypoArgus` explicitly — the local `origin` remote points to an internal Git server, so `gh` cannot infer the GitHub repo from the clone.

## Pull requests as a triage surface

**PRs as a request surface: no.** `/triage` does not pull external PRs into the queue; only issues run through the triage state machine.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Run `gh issue view <number> -R Karlzzb/HypoArgus --comments`.
