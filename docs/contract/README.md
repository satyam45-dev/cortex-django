# The contract

These three files are a **frozen, vendored copy** of the client this API must
satisfy. They are the reference implementation's frontend, and they are the
reason every response shape in this repo is what it is.

They are **not** built, imported, linted, or executed here. Nothing under `src/`
or `cortex/` may import from this directory. They exist to be *read*.

| File | What it pins |
|---|---|
| `types.ts` | Every response shape, field name, and nullability. `string \| null` means the JSON carries `null` — not `""`, not an absent key. |
| `api.ts` | Which endpoint is called with what, and the two error strings the client redirects on: `llm_key_required` → `/settings`, `no_sources_connected` → `/connections`. |
| `useRunStream.ts` | The 14 SSE event names, the `id:`/`event:` framing, and the dedupe-by-seq behaviour that makes a replayed stream safe. |

**Authority order** when they disagree with anything else: `types.ts` →
`api.ts` → `useRunStream.ts` → the Go source at `~/Projects/cortex/backend/`.

Do not edit these to make an implementation pass. That inverts the whole point:
the contract is fixed, and the backend moves to meet it. If one of them is
genuinely wrong, the fix lands in the reference implementation first.

The live app they came from is at `~/Projects/cortex/frontend` — point its
`NEXT_PUBLIC_API_URL` at this backend to exercise it end to end.
