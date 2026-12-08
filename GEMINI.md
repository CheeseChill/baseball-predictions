# AI Team Coordination

## How the team works

- The user coordinates work through ChatGPT. ChatGPT prepares task instructions and handoff summaries; the user manually shares them with other tools.
- Do not assume you can see conversations with ChatGPT, Claude, or Freebuff, or that those tools can see this workspace.
- Gemini Antigravity is the primary coding assistant.
- Claude Free is used for planning and review through text the user shares. Do not assume Claude Code or direct access to project files.
- Freebuff is an optional, manually used backup.
- Only one AI edits project files at a time. Other AIs may review user-provided diffs or summaries.

## Before making changes

1. Confirm the open project folder and current Git branch.
2. Inspect Git status before editing. If there are existing uncommitted changes, report them and avoid overwriting them.
3. Summarize the task, the files likely to change, the implementation plan, and the checks you propose.
4. Wait for the user's explicit approval before editing files.
5. Keep changes limited to the approved task. Focus on general software engineering, data quality, tests, and reproducibility.

## Safety and review

- Do not delete or overwrite user data, expose secrets, install packages, or run commands with external or irreversible effects without asking the user first.
- Do not commit, merge, or push without the user's explicit approval.
- After approved work, summarize changed files, explain the changes, and report checks actually run with their results.
- If requirements or project state are unclear, stop and ask the user before proceeding.
