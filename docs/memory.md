# Agent Memory

Persistent memory for agents working on this project. It records only what
can't be determined by reading the code: deliberate decisions that look wrong
at a glance, and footguns that are easy to reintroduce. If the code already
explains it, it doesn't belong here.

## Permission paths follow symlinks on purpose

`Session.resolve_permission` canonicalizes paths with `os.path.realpath()`,
which follows symlinks deliberately (commit b366219, "Canonicalize permission
paths to block traversal and symlinks"). A symlink must be checked against the
file the OS will actually open, or it can escape the granted scope. Do not
"fix" this back to `Path.absolute()`/`resolve()` to avoid symlinks. The full
resolution order and the temp/cwd/else default bits (7/4/0) live in
`resolve_permission`.

## Reassign packed dicts; don't mutate the value you read

`config`, `metadata`, and `permissions` are properties that `packify.unpack`
fresh bytes on every read and `pack` on write. Mutating the dict you get back
is therefore discarded — assign the whole value back through the setter so it
gets repacked:

```python
perms = session.dbsession.permissions
perms['files'][path] = perm
session.dbsession.permissions = perms  # required, or the change is lost
```

## Track measured tokens before add_message

The harness calls `track_measured_tokens` *before* `add_message` for the
assistant response (see `ChatHarness._process_message`). A measurement only
covers the history persisted at request time. Tracking after `add_message`
would anchor the baseline sequence at the response, which the measurement
doesn't cover; the response would never enter the unassigned set, its share
would leak into later messages, and threshold checks would undercount until
the next distribution.

## FSM callbacks don't survive pack/unpack

FSM context (including `token_baselines`) survives `pack()`/`unpack()`, but
callbacks do not. `Session.load_fsm_data` re-attaches the autosave transition
hooks; event hooks are the caller's responsibility. Consumers that register
event hooks (e.g. `ChatHarness` autocompact) must re-register after every
session bind or rebind.

## Fake inference server is stateless

`scripts/fake_server.py` derives the turn index from the number of assistant
messages in the request. A mid-loop compaction that folds away an assistant
turn resets the counter, so a scripted tool loop keeps issuing tool calls
forever. Match `server_format` (`llamacpp` default, or `--ollama`) to the
client under test.
