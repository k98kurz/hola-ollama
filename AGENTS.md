# Overview

This project is a WIP agentic harness system for Ollama. The goal is to allow
package users to build robust, custom agents/workflows using LLMs served by a
local Ollama service. This is a library, not an application. 

# Setup

```bash
source venv/bin/activate  # REQUIRED before ALL Python commands
```

# Forbidden Commands

- NEVER, under ANY CIRCUMSTANCES, run `pip install` on ANYTHING. NEVER.
- NEVER, under ANY CIRCUMSTANCES, run `git checkout` on a file. NEVER.
- NEVER, under ANY CIRCUMSTANCES, run `git stash`. NEVER.
- NEVER, under ANY CIRCUMSTANCES, run `git reset` or `git reset --hard`. NEVER.
- Do not emit a large `export CI=true ...` nonsense prefix before commands.

# Testing & Building Convention

- Use a TDD approach: first change the test and verify it fails; then update the
  code and make sure it passes; then, if relevant, refactor
- Do NOT embed magic strings/values throughout control logic.
- Do NOT create infinite constants for strings or numbers that appear in only one
  or two places. Constants are for control logic, i.e. `if` conditions.
- Do NOT assume that every method must be private (prefixed with `_`). ALWAYS use
  ordinary method names unless you have a specific reason not to.
- Minimize pointless churn; if a line of code works as written, don't change it.
- Minimize number of lines; if an expression fits on one line without going over
  the char limit, do not split across multiple lines (e.g. `value_assert`s).
- When writing ephemeral test code, use a minimum number of print statements to
  conserve output tokens.
- NEVER create sessions with `portable=False` in tests. ALWAYS use `portable=True`.
- NO MOCKS. We want to prove that things actually work, not that we can pretend that
  they work. I'm sick of stupid mocks obscuring broken code.
- Use the temp/ directory in the project for temporary files.
- When testing ollama anything, use granite4.1:3b or qwen3.5:2b as the model.
- For the Build agent: use a todo list to track your work for anything non-trivial
  - If you see only `todowrite` and not `todoread`, immediately halt and report
- If you encounter anything requiring a major change in plans, stop and discuss
- Do not worry about backwards compatibility; this project is under development,
  incomplete, and has never been used anywhere.
- Do NOT use pytest. This project uses unittest EXCLUSIVELY.
- NEVER use `git add`, `git checkout`, `git restore`, etc. The management of the
  repository is left to humans.
- Use `assert` statements where possible in tests, not `self.assertX`
  - Exception: use `with self.assertRaises(SomeErrorClass) as e:` when testing errors
  - Pass context for debugging, e.g. `assert "text" in some_str, some_str`
- When running tests, DO NOT use `2>&1 | tail -5`. Look at the whole, normal output.
- Do NOT worry about backwards compatibility. This project is an early alpha. Just
  make the changes.
- Do NOT waste time calling bash or python just to print out summaries.
- Do NOT use `python -m unittest discover tests` when making small changes in
  files covered by specific test files. Just execute the correct test file. DO
  NOT RUN ALL TESTS ALL THE TIME.
- Tests that call Ollama are EXPENSIVE. They burn CPU, take real time, and
  grind the user's hardware. Treat every Ollama-calling test run as a costly
  operation, not a free one.
- Run an Ollama-calling test file ONCE, then read the full output. Do NOT
  re-run the same file over and over with grep suffixes, different flags, or
  minor variations. If you need something from the output, it is already
  captured -- search it, don't re-run it.
- NEVER re-run Ollama-calling tests in a loop: not after every small edit, not
  during review, not "just to check". Make your changes, then run the relevant
  tests ONE time. If you already ran them and made only doc/comment changes,
  do NOT run them again.
- Write concise, meaningful tests, not a thousand pointless tests. Test important
  details, not irrelevant shite. Don't write a dozen test classes with 2 cases each;
  test classes should bundle related test methods together.
- Tries ALWAYS equals retries + 1.
- Do NOT make unauthorized edits to tickets. Update ONLY the ticket status.
- When you add or delete a test, update the test count in readme.md; use
  `python scripts/count_tests.py | tail -1`

## Tool Construction Rules

- Use type_assert and value_assert within tool bodies
- Do NOT raise ToolExecutionError within a tool body for type or value checking
- ToolExecutionError is for the tool execution *system* to raise, NOT tools

## Compaction and Conversation History

- DO NOT INSERT MESSAGES
- HISTORIES ARE APPEND ONLY

## Agent Memory

`docs/memory.md` contains important architectural decisions, patterns, and gotchas
that have been learned through development. Agents should read this file before
starting work to avoid rediscovering information or making the same mistakes.

Note: This file is NOT for agents to automatically write to. It contains curated
knowledge maintained by the user.

# Code Style

See `docs/code_style.md` for the code style guidelines.
