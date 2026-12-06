# AVAIL Gemma proxy

Cloudflare Worker that exposes Google Gemma 4 26B through the Workers AI
binding as an OpenAI-compatible `POST /v1/chat/completions` endpoint.

Deploy:

```bash
cd cloudflare/gemma-proxy
npx wrangler deploy
npx wrangler secret put PROXY_TOKEN
```

The proxy requires `Authorization: Bearer <PROXY_TOKEN>`. The web app should
use the same value as `AVAIL_LLM_API_KEY` and set:

```text
AVAIL_LLM_PROVIDER=gemma
AVAIL_LLM_BASE_URL=https://avail-gemma-proxy.<account>.workers.dev/v1
AVAIL_LLM_MODEL=@cf/google/gemma-4-26b-a4b-it
```

This is a hosted public endpoint, so the token is required to prevent abuse.
The model is served by Cloudflare Workers AI; it is not a local Ollama model.
