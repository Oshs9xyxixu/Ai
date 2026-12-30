export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // جلب المودل من Hugging Face عبر السيرفر بدون حظر CORS
    if (url.pathname === "/model.onnx") {
      const hfUrl = "https://huggingface.co/Abdullahsam/minigpt/resolve/main/model.onnx?download=true";
      const resp = await fetch(hfUrl, { redirect: "follow" });

      if (!resp.ok) {
        return new Response(`Failed to fetch model from HF: ${resp.status}`, {
          status: resp.status
        });
      }

      return new Response(resp.body, {
        status: resp.status,
        headers: {
          "Content-Type": "application/octet-stream",
          "Access-Control-Allow-Origin": "*",
          "Cache-Control": "public, max-age=86400"
        }
      });
    }

    // باقي الملفات (index.html, config.json, tokenizer.json) تفتح طبيعي
    return env.ASSETS.fetch(request);
  }
};
