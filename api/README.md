# Universal API v1 (experimental)

A single local model service can be used from any HTTP/JSON-capable language. All routes require an `Authorization: Bearer <token>` header. The reference service binds to `127.0.0.1` only, defaults to port 8765, and is not a production or multi-tenant server. Clients accept HTTPS for future secured gateways. Do not expose the reference service directly to the Internet. No trained weights are included: inference requests return HTTP 503 until a trusted backend is explicitly integrated. Health means transport is alive, not model ready.

Start locally after installing the project (POSIX shell):

```sh
export ZUIM_API_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m zuim.service --port 8765
```

Use the same token in a separate client environment. Never commit it or put it in browser/mobile code. All requests use UTF-8 JSON; POST requests require `Content-Type: application/json`. Maximum body is 65,536 bytes, each string at most 8,192 characters, one embedding input per request and at most 32 candidates for list-based tasks. Generation limit is 1–256 new tokens. These are transport limits, not model token or memory guarantees.

| Method | Route | Body |
|---|---|---|
| GET | `/v1/health` | none |
| GET | `/v1/capabilities` | none |
| POST | `/v1/embed` | `{"texts":["query"]}` |
| POST | `/v1/classify` | `{"text":"input","labels":["label"]}` |
| POST | `/v1/rank` | `{"query":"query","documents":["document"]}` |
| POST | `/v1/select-tool` | `{"instruction":"task","tools":["candidate"]}` |
| POST | `/v1/extract` | `{"text":"input","fields":["field"]}` |
| POST | `/v1/generate` | `{"prompt":"input","max_new_tokens":64}` |
| POST | `/v1/analyze` | `{"text":"input"}` |

Successful inference uses `{"result": ...}`. Exact task-specific output schemas and embedding-space binding must be finalized and validated with the qualified backend; synthetic test responses are not production contracts. Errors use `{"error":{"code":"..."}}`: 400 invalid request, 401 unauthorized, 404 unknown route, 413 body limit, 415 unsupported content type, 503 model unavailable, 500 backend error. Do not automatically execute proposed tools. No automatic retries, model downloads, or outbound tool execution are performed by the reference server.

See [OpenAPI contract](openapi.json) and [language examples](../docs/integration-guide.md). For production, separately implement authenticated tenant isolation, quotas, TLS, bounded concurrency and timeouts, model-level input/output validation, embedding fingerprints, measured RAM budgets, and release qualification.
