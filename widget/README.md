# Xeny KB studio

Tester page for the knowledge service. It is a Next.js app styled with shadcn/ui. The API on port 8000 does not serve this page.

The browser talks only to this app. `/health`, `/ready`, and `/v1/*` are proxied to the API.

Start the API first (`python main.py` from the repo root), then:

```powershell
cd widget
npm install
npm run dev
```

Open http://localhost:3000. The API key field starts as `xeny_dev_local`. The page remembers the key and the corpus id in this browser.

If the API is not on `http://127.0.0.1:8000`, set `KB_API_ORIGIN` before `npm run dev`.
