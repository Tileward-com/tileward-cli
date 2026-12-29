# Context in front of your own model

Serve the model yourself and still send it only the part of the conversation a turn needs. An
interceptor sits between your application and your model. On each chat completion it asks Tileward
Context for the messages to send, forwards them to your model, and hands the model's answer back
so later turns can recall it. Your model, its address and its credentials stay where they are.

It comes two ways, built on the same code:

- **In your process:** `ContextTransport`, an httpx transport for any client that takes an httpx
  client: the OpenAI SDK, LangChain, LlamaIndex.
- **Beside your model:** `twcli context proxy`, an OpenAI-compatible endpoint your application
  points its base URL at.

## What leaves your network

| Goes to Tileward Context | Stays with you |
| --- | --- |
| The messages of each chat completion that names a conversation | Your model's address and credentials |
| The tool definitions of a request that has them | Every other request to your model |
| Your model's answers to those requests | Requests with no conversation, or with `off` |

All of it goes to the Tileward API host (`https://api.tileward.com`, or `TILEWARD_BASE_URL`) with
your Tileward key. The Tileward key never goes to your model, and your model's key never goes to
Tileward.

## Naming the conversation

Each chat request carries `X-Tileward-Conversation`: the same id on every turn of a conversation,
and a different id for a different conversation. The interceptor removes the header before the
request reaches your model.

| Header | What happens |
| --- | --- |
| `X-Tileward-Conversation: <id>` | Context picks the messages; the answer is stored for later turns |
| `X-Tileward-Conversation: off` | The turn goes to your model whole and is kept out of the thread |
| none | The request goes to your model exactly as sent; Context is not called |

A request with tools, or with images or other non-text parts, goes to your model whole.

## In your process: `ContextTransport`

```python
import httpx
from openai import OpenAI
from tileward.context import ContextTransport

model = OpenAI(
    base_url="http://my-model:8000/v1",
    api_key="...",                       # your model's key, if it has one
    default_headers={"X-Tileward-Conversation": "ticket-20417"},
    http_client=httpx.Client(transport=ContextTransport()),  # Tileward key from TILEWARD_API_KEY
)

model.chat.completions.create(model="my-model", messages=transcript)  # the whole transcript
```

Send the whole transcript every turn, as you would without Context. Streaming works the same way:
chunks reach your code as your model produces them.

One client per conversation is simplest. To share one client across conversations, set the header
per call instead:

```python
model.chat.completions.create(
    model="my-model",
    messages=transcript,
    extra_headers={"X-Tileward-Conversation": conversation_id},
)
```

LangChain takes the same client:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://my-model:8000/v1",
    model="my-model",
    default_headers={"X-Tileward-Conversation": "ticket-20417"},
    http_client=httpx.Client(transport=ContextTransport()),
)
```

For `httpx.AsyncClient` and `AsyncOpenAI`, use `AsyncContextTransport`. Close the client, or use it
as an async context manager, so answers still being stored when your program ends are kept.

| Argument | Default | |
| --- | --- | --- |
| `transport` | `httpx.HTTPTransport()` | how requests reach your model: pass your own for TLS or proxy settings |
| `tileward_key` | `TILEWARD_API_KEY` | your Tileward API key |
| `base_url` | `TILEWARD_BASE_URL`, then `https://api.tileward.com` | the Tileward API host |
| `timeout` | `3.0` | seconds to wait for Context before sending a turn whole |
| `reply_timeout` | `10.0` | seconds to wait when storing an answer |
| `on_compress` | none | called once per chat completion with what Context did |
| `tileward_client` | a new `httpx.Client` | the client for calls to Tileward, e.g. one that goes through your egress proxy |

## Beside your model: `twcli context proxy`

```bash
export TILEWARD_API_KEY=tw_live_...
twcli context proxy --upstream http://my-model:8000/v1
```

Point your application's base URL at `http://127.0.0.1:8088/v1` and send the conversation header
on each chat request. The proxy forwards every `/v1` request to `--upstream`; your application's
own `Authorization` header goes to your model. `GET /healthz` is answered by the proxy itself.

| Option | Default | |
| --- | --- | --- |
| `--upstream` | required | your model's OpenAI-compatible base URL, ending in `/v1` |
| `--listen` | `127.0.0.1:8088` | `HOST:PORT` to serve on |
| `--context-timeout` | `3.0` | seconds to wait for Context before sending a turn whole |
| `--timeout` | `600.0` | seconds to wait for your model |

The proxy logs one line per chat completion: what Context saved, or why the turn went whole. A
proxy listening beyond `127.0.0.1` uses your Tileward key for anyone who can reach its port, so
keep it inside the network your application runs in.

### On Kubernetes

Build the image from the repository root, then run it next to your model:

```bash
docker build -f deploy/context-proxy/Dockerfile -t tileward-context-proxy .
```

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: context-proxy
spec:
  replicas: 1
  selector:
    matchLabels: {app: context-proxy}
  template:
    metadata:
      labels: {app: context-proxy}
    spec:
      containers:
        - name: proxy
          image: tileward-context-proxy:latest
          args: ["--upstream", "http://my-model:8000/v1"]
          env:
            - name: TILEWARD_API_KEY
              valueFrom:
                secretKeyRef: {name: tileward, key: api-key}
          ports:
            - containerPort: 8088
          readinessProbe:
            httpGet: {path: /healthz, port: 8088}
---
apiVersion: v1
kind: Service
metadata:
  name: context-proxy
spec:
  selector: {app: context-proxy}
  ports:
    - port: 8088
      targetPort: 8088
```

Each proxy stores a conversation's answers in the order they were given. Keep one replica, or send
each conversation's turns to the same replica.

## When Context does not answer

Your model always gets the request. If Context times out, cannot be reached, or answers with an
error, the request goes to your model as your application sent it, and your application gets your
model's answer. If storing an answer fails, the failure is logged and your application is not told.

Each fallback is logged by the `tileward.context` logger, and `on_compress` receives it:

```python
def record(info):
    # conversation, compressed, reason, saved_tokens; used_tokens and items when compressed
    metrics.observe(info)

ContextTransport(on_compress=record)
```

| `reason` | |
| --- | --- |
| `None` | compressed |
| `no_conversation`, `off` | no conversation header, or `off` |
| `tools`, `nontext` | the request has tools, or non-text parts |
| `short_history`, `nothing_older`, `no_saving` | nothing earlier in the conversation was worth leaving out |
| `allowance_spent`, `insufficient_balance` | the turn was stored, and not recalled, because of the plan or the balance |
| `timeout`, `unreachable`, `context_error`, `invalid_response`, `context_unavailable` | Context did not answer in time or could not be used |
| `unreadable_request` | the request body was not a chat completion |

A compressed answer carries `X-Tileward-Context-Saved`: the tokens left out of the request your
model got.
