# Podcast Summarizer — Next.js Frontend

## Quick Start

```bash
# Install dependencies
npm install

# Generate types from FastAPI OpenAPI spec (requires backend running)
npm run codegen

# Start dev server
npm run dev
```

Open [http://localhost:3001](http://localhost:3001).

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_BACKEND_URL` | `http://localhost:8000` | FastAPI backend URL |
| `BACKEND_URL` | `http://localhost:8000` | Server-side backend URL (for rewrites) |

## Type Generation

Before building, generate TypeScript types from the FastAPI OpenAPI spec:

```bash
# Start backend first
cd .. && python -m uvicorn src.api.app:app --port 8000 &

# Generate types
npm run codegen
```

This creates `lib/types.ts` from the backend's `/openapi.json`.

## Project Structure

```
frontend/
├── app/
│   ├── layout.tsx              Root layout (RTL, Arabic-first)
│   ├── page.tsx                Landing page
│   ├── login/page.tsx          JWT login
│   ├── episodes/
│   │   ├── page.tsx            Episode library (paginated, search)
│   │   ├── new/page.tsx        Upload / paste URL
│   │   └── [id]/page.tsx       Episode detail (player + transcript + search)
│   ├── jobs/[id]/page.tsx      Job progress (SSE)
│   └── dashboard/page.tsx      Quota, tier, usage
├── lib/
│   ├── api.ts                  Typed fetcher (TanStack Query)
│   ├── auth.ts                 Auth context (JWT in localStorage)
│   ├── providers.tsx           QueryClient + AuthProvider
│   └── types.ts                Generated from OpenAPI (npm run codegen)
├── next.config.ts              API rewrites to backend
├── tailwind.config.ts          RTL plugin, Arabic font stack
└── package.json
```

## Docker

```bash
docker build -t podcast-frontend .
docker run -p 3000:3000 -e BACKEND_URL=http://backend:8000 podcast-frontend
```

## Architecture Notes

- **Auth**: JWT stored in localStorage; injected as `Authorization: Bearer` on every API call
- **RTL**: `dir="rtl"` on `<html>`, IBM Plex Sans Arabic font, mirrored layout
- **Audio**: HTML5 `<audio>` with `controls`; WaveSurfer.js integration planned for Phase 6 polish
- **SSE**: `EventSource` on `/api/jobs/{id}/events` for real-time job progress
- **Search**: In-episode semantic search via `/api/episodes/{id}/segments?q=`
