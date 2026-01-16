import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";
type Context = { params: Promise<{ path: string[] }> };

async function proxy(request: NextRequest, context: Context) {
  const path = (await context.params).path.join("/");
  const allowed =
    request.method === "POST"
      ? /^replay\/[0-9]+\/next$/.test(path)
      : /^(health|models|replay|units|history\/[0-9]+)$/.test(path);
  if (!allowed)
    return NextResponse.json(
      { detail: "Unknown console route" },
      { status: 404 },
    );
  // The console uses same-origin requests. Block form posts from other origins.
  const origin = request.headers.get("origin");
  const forwardedHost = request.headers.get("host");
  if (
    request.method === "POST" &&
    origin &&
    (!URL.canParse(origin) || new URL(origin).host !== forwardedHost)
  ) {
    return NextResponse.json(
      { detail: "Request origin rejected" },
      { status: 403 },
    );
  }
  const url = new URL(
    "/" + path,
    process.env.API_ORIGIN || "http://127.0.0.1:8000",
  );
  url.search = request.nextUrl.search;
  try {
    const result = await fetch(url, {
      method: request.method,
      cache: "no-store",
      signal: AbortSignal.timeout(120000),
      redirect: "error",
    });
    return new Response(result.body, {
      status: result.status,
      headers: {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return NextResponse.json(
      { detail: "Inference API unavailable" },
      { status: 503 },
    );
  }
}
export const GET = proxy;
export const POST = proxy;
