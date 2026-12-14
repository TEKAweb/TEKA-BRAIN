# 19 — External Connector Interfaces (TEK01.4 Phase 6)

> Status: `IMPLEMENTED AND VERIFIED` (contracts + tests only — deliberately inactive)
> Module: `teka_brain/ai/connectors.py` · Companion: `docs/en/tek01_4_release.md`

## 1. Purpose

TEK01.4 prepares stable interfaces for future language, vision and audio connectors
without activating any of them. No real external model is called, no data leaves the
process, and nothing can write into the policy or trusted knowledge. This preserves the
TEK01.3 architecture boundary: external models are optional, offline-first, and always
behind a validation gate.

## 2. Components

- **`BaseConnector`** — shared contract: `describe()` metadata + `invoke(payload, auth)`
  returning a structured `AdapterResponse`. Every connector logs authorized invocations
  only, and in offline mode returns a structured refusal (`ok=False`,
  `error="offline_mode_no_network"`, `content=None`) without any network activity.
- **`LanguageConnector` / `VisionConnector` / `AudioConnector`** — capability-tagged
  subclasses (`capability ∈ {language, vision, audio}`), all inactive by default.
- **`AuthorizationToken`** — explicit grant object (`granted: bool`, `scope: read |
  write-external`). There is no implicit permission; a `granted=False` token cannot even
  be registered (`AuthorizationDenied`).
- **`ConnectorRegistry`** — the single point for describing and invoking external
  capabilities. Registering a connector means "describable", not "allowed"; invocation
  without an explicit token returns `error="no_authorization"`.

## 3. Guarantees (tested)

| Guarantee | Test |
|---|---|
| All connectors inactive by default | `test_connectors_inactive_by_default` |
| Invocation without authorization is refused, no call made | `test_invoke_without_authorization_refused` |
| Token must match the connector capability | `test_invoke_wrong_capability_token_refused` |
| Granted token + offline mode ⇒ structured refusal, `content=None` | `test_invoke_with_grant_but_offline_refused` |
| `granted=False` tokens are rejected at registration | `test_ungranted_token_rejected` |
| Unknown capability ⇒ structured refusal | `test_unknown_connector_refused` |
| No payload ever crosses the boundary in TEK01.4 | `test_connector_never_returns_content_offline` |

## 4. What will change in a future release

Activating a connector requires: (1) an explicit user authorization per capability,
(2) a concrete transport implementation inside `invoke()`, (3) outputs routed through
the TEK01.3 `ValidationGate` and `ExternalKnowledgeBroker` so that external knowledge
enters memory only with `origin="external"` and `validation_status="unverified"`, and
can never modify the Q-table or verified facts directly.

## 5. References

- `tests/test_transfer_connectors_tek01_4.py` (connector section)
- `teka_brain/ai/adapter.py` — TEK01.3 adapter layer (unchanged)
- `docs/09_limitations_ethics.md` — ethics framework
