const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8080";

interface FetchOptions extends RequestInit {
  token?: string;
}

class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: unknown) {
    const detailStr = formatErrorDetail(detail);
    super(`API ${status}: ${detailStr}`);
    this.status = status;
    this.detail = detailStr;
  }
}

/**
 * FastAPI returns Pydantic validation errors as `detail: [{type, loc, msg, input}, ...]`,
 * plain HTTPException as `detail: "..."`, and sometimes nested objects.
 * Always return a renderable string.
 */
function formatErrorDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        if (typeof d === "string") return d;
        if (d && typeof d === "object") {
          const obj = d as Record<string, unknown>;
          const loc = Array.isArray(obj.loc) ? obj.loc.join(".") : "";
          const msg = typeof obj.msg === "string" ? obj.msg : JSON.stringify(d);
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(d);
      })
      .join("; ");
  }
  if (detail && typeof detail === "object") {
    const obj = detail as Record<string, unknown>;
    if (typeof obj.msg === "string") return obj.msg;
    return JSON.stringify(detail);
  }
  return String(detail ?? "Unknown error");
}

async function apiFetch<T>(
  path: string,
  options: FetchOptions = {},
): Promise<T> {
  const { token, ...init } = options;

  // Don't force a Content-Type when sending FormData — the browser must set it
  // to "multipart/form-data; boundary=..." itself, otherwise FastAPI can't
  // parse the fields.
  const isFormData =
    typeof FormData !== "undefined" && init.body instanceof FormData;

  const headers: Record<string, string> = {
    ...(isFormData ? {} : { "Content-Type": "application/json" }),
    ...(init.headers as Record<string, string>),
  };

  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const res = await fetch(`${BACKEND_URL}${path}`, {
    ...init,
    headers,
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(res.status, body.detail || res.statusText);
  }

  // Handle SSE streams
  if (res.headers.get("content-type")?.includes("text/event-stream")) {
    return res as unknown as T;
  }

  return res.json();
}

// ── Typed API methods ────────────────────────────────────────────────────

export const api = {
  // Auth
  login: (username: string, password: string) =>
    apiFetch<{ access_token: string; token_type: string }>("/api/auth/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ username, password }),
    }),

  getMe: (token: string) =>
    apiFetch<{
      username: string;
      tier: string;
      quota_episodes_per_day: number;
      quota_seconds_per_day: number;
    }>("/api/auth/me", { token }),

  getQuota: (token: string) =>
    apiFetch<{
      username: string;
      tier: string;
      date: string;
      used_episodes: number;
      limit_episodes: number;
      used_seconds: number;
      limit_seconds: number;
    }>("/api/auth/quota", { token }),

  // Episodes
  listEpisodes: (token: string, params?: { limit?: number; offset?: number; q?: string }) => {
    const qs = new URLSearchParams();
    if (params?.limit) qs.set("limit", String(params.limit));
    if (params?.offset) qs.set("offset", String(params.offset));
    if (params?.q) qs.set("q", params.q);
    return apiFetch<{
      episodes: EpisodeSummary[];
      total: number;
      offset: number;
      limit: number;
    }>(`/api/episodes?${qs}`, { token });
  },

  getEpisode: (token: string, id: string) =>
    apiFetch<EpisodeDetail>(`/api/episodes/${id}`, { token }),

  deleteEpisode: (token: string, id: string) =>
    apiFetch<void>(`/api/episodes/${id}`, { method: "DELETE", token }),

  searchSegments: (token: string, episodeId: string, q: string, topK = 10) =>
    apiFetch<SegmentHit[]>(
      `/api/episodes/${episodeId}/segments?q=${encodeURIComponent(q)}&top_k=${topK}`,
      { token },
    ),

  submitCorrection: (token: string, episodeId: string, data: {
    segment_id: string;
    corrected_text: string;
    note?: string;
  }) =>
    apiFetch<{ status: string }>(`/api/episodes/${episodeId}/correct`, {
      method: "POST",
      token,
      body: JSON.stringify(data),
    }),

  // Jobs
  getJob: (token: string, jobId: string) =>
    apiFetch<{ job_id: string; status: string; result?: unknown; error?: string }>(
      `/api/jobs/${jobId}`,
      { token },
    ),

  getJobEvents: (jobId: string) =>
    `${BACKEND_URL}/api/jobs/${jobId}/events`,

  // Podcast processing
  processPodcast: (token: string, formData: FormData) =>
    apiFetch<ProcessResult>("/api/podcast/process", {
      method: "POST",
      token,
      headers: {} as Record<string, string>, // let browser set multipart
      body: formData as unknown as BodyInit,
    }),

  processPodcastUrl: (
    token: string,
    data: { url: string; title?: string; language?: string },
  ) =>
    apiFetch<ProcessResult>("/api/podcast/url", {
      method: "POST",
      token,
      body: JSON.stringify(data),
    }),

  // Export
  getExportUrl: (episodeId: string, format: "srt" | "vtt" | "json") =>
    `${BACKEND_URL}/api/podcast/${episodeId}/export?format=${format}`,
};

// ── Types ──────────────────────────────────────────────────────────────────

export interface EpisodeSummary {
  episode_id: string;
  title: string;
  duration_seconds: number;
  language: string;
  created_at: string;
  summary_preview: string;
  num_speakers: number;
  keywords: string[];
  asr_model_id: string;
  is_indexed: boolean;
}

export interface EpisodeDetail {
  episode_id: string;
  title: string;
  duration_seconds: number;
  language: string;
  created_at: string;
  updated_at: string;
  transcript_text: string;
  summary_text: string;
  keywords: string[];
  num_speakers: number;
  asr_model_id: string;
  summary_model_id: string;
  asr_processing_time: number;
  summary_processing_time: number;
  total_processing_time: number;
  timings: Record<string, number>;
  is_indexed: boolean;
  wer: number | null;
  rouge1: number | null;
  rougeL: number | null;
  audio_url: string;
  export_urls: Record<string, string>;
}

export interface SegmentHit {
  segment_id: string;
  start_time: number;
  end_time: number;
  speaker_id: string;
  text: string;
  score: number;
}

export interface ProcessResult {
  success: boolean;
  episode_id: string;
  title: string;
  transcription: string;
  summary: string;
  keywords: string[];
  total_time: number;
  timings: Record<string, number | string>;
}

export { ApiError };
