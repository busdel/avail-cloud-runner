const MODEL = "@cf/google/gemma-4-26b-a4b-it";

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, { headers: { "access-control-allow-origin": "*", "access-control-allow-headers": "authorization,content-type", "access-control-allow-methods": "POST,OPTIONS" } });
    }
    if (request.method !== "POST") return json({ error: "method not allowed" }, 405);
    const auth = request.headers.get("authorization") || "";
    const expected = `Bearer ${env.PROXY_TOKEN || ""}`;
    if (!env.PROXY_TOKEN || auth !== expected) return json({ error: "unauthorized" }, 401);
    let body;
    try { body = await request.json(); } catch { return json({ error: "invalid json" }, 400); }
    const messages = body.messages || [];
    const max_tokens = body.max_tokens || 512;
    const temperature = body.temperature ?? 0.2;
    const out = await env.AI.run(MODEL, { messages, max_tokens, temperature });
    const content = out.response || out.result?.response || out.choices?.[0]?.message?.content || "";
    if (!content) return json({ error: "empty model response" }, 502);
    return json({
      id: "avail-gemma-proxy",
      object: "chat.completion",
      model: MODEL,
      choices: [{ index: 0, message: { role: "assistant", content }, finish_reason: "stop" }],
    });
  },
};
