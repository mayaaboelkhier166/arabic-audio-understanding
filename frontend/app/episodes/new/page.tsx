"use client";

import { useAuth } from "@/lib/auth";
import { api, ApiError } from "@/lib/api";
import { useState, useRef, useCallback } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";

/* ── Types ─────────────────────────────────────────────────── */

interface StageOutputs {
  transcription?: { text: string; duration?: number; time?: number };
  summarization?: { text: string; compression?: number; time?: number };
  keywords?: { matches: { keyword: string; score: number }[] | string[]; count?: number; time?: number };
  diarization?: { num_speakers: number; speakers?: string[]; time?: number };
  embedding?: { dimensions: number; time?: number };
}

interface ProgressInfo {
  stage: string;
  percent: number;
  detail: string;
  episode_id?: string;
  outputs?: StageOutputs;
}

const STAGE_LABELS: Record<string, string> = {
  upload: "رفع الملف",
  download: "تحميل الصوت",
  transcription: "تفريغ النص",
  transcription_done: "تفريغ النص",
  summarization: "تلخيص",
  summarization_done: "تلخيص",
  keywords: "استخراج الكلمات المفتاحية",
  keywords_done: "استخراج الكلمات المفتاحية",
  diarization: "تحديد المتحدثين",
  diarization_done: "تحديد المتحدثين",
  embedding: "توليد التمثيلات",
  embedding_done: "توليد التمثيلات",
  indexing: "فهرسة الحلقة",
  complete: "اكتمل",
  failed: "فشل",
};

/* ── Component ─────────────────────────────────────────────── */

export default function NewEpisodePage() {
  const { token } = useAuth();
  const router = useRouter();
  const [tab, setTab] = useState<"upload" | "url">("upload");
  const [title, setTitle] = useState("");
  const [url, setUrl] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [fileKey, setFileKey] = useState(0);
  const [language, setLanguage] = useState<"auto" | "ar" | "en">("auto");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState<ProgressInfo | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  const startProgressStream = useCallback(
    (jobId: string) => {
      if (eventSourceRef.current) eventSourceRef.current.close();

      const es = new EventSource(api.getJobEvents(jobId));
      eventSourceRef.current = es;

      es.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          const r = data.result;
          if (r && r.stage) {
            setProgress(r as ProgressInfo);
          }
          if (data.status === "completed") {
            es.close();
            eventSourceRef.current = null;
            if (r?.episode_id) {
              setTimeout(() => router.push(`/episodes/${r.episode_id}`), 2000);
            }
          }
          if (data.status === "failed") {
            es.close();
            eventSourceRef.current = null;
            setError(data.error || "فشلت المعالجة");
            setLoading(false);
          }
        } catch { /* ignore */ }
      };

      es.onerror = () => {
        es.close();
        eventSourceRef.current = null;
      };
    },
    [router],
  );

  function cleanupStream() {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
  }

  async function handleUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!token || !file) return;
    setError("");
    setLoading(true);
    setProgress({ stage: "upload", percent: 5, detail: "رفع الملف..." });
    try {
      const formData = new FormData();
      formData.append("audio", file);
      formData.append("title", title);
      formData.append("language", language);
      const res = await api.processPodcast(token, formData);
      const jobId = (res as unknown as { job_id: string }).job_id;
      if (jobId) {
        startProgressStream(jobId);
      }
      setFile(null);
      setFileKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "تعذر الاتصال بالخادم. تأكد أن FastAPI يعمل على المنفذ 8080.");
      setLoading(false);
      cleanupStream();
    }
  }

  async function handleUrl(e: React.FormEvent) {
    e.preventDefault();
    if (!token || !url) return;
    setError("");
    setLoading(true);
    setProgress({ stage: "download", percent: 5, detail: "تحميل الصوت..." });
    try {
      const res = await api.processPodcastUrl(token, { url, title, language });
      const jobId = (res as unknown as { job_id: string }).job_id;
      if (jobId) {
        startProgressStream(jobId);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "تعذر الاتصال بالخادم. تأكد أن FastAPI يعمل على المنفذ 8080.");
      setLoading(false);
      cleanupStream();
    }
  }

  if (!token) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Link href="/login" className="text-primary hover:underline">تسجيل الدخول</Link>
      </div>
    );
  }

  const outputs = progress?.outputs;

  return (
    <div className="min-h-screen">
      <header className="border-b">
        <div className="container mx-auto flex h-14 items-center gap-4 px-4">
          <Link href="/episodes" className="text-sm text-muted-foreground hover:underline">← الحلقات</Link>
          <h1 className="text-lg font-semibold">حلقة جديدة</h1>
        </div>
      </header>

      <main className="container mx-auto max-w-2xl px-4 py-8 space-y-6">
        {/* ── Error ──────────────────────────────────────── */}
        {error && (
          <div className="rounded-md bg-destructive/10 p-3 text-sm text-destructive">{error}</div>
        )}

        {/* ── Progress bar + stage outputs ───────────────── */}
        {loading && progress && (
          <div className="space-y-4">
            {/* Progress bar */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-sm">
                <span className="font-medium">{STAGE_LABELS[progress.stage] || progress.detail}</span>
                <span className="text-muted-foreground">{progress.percent}%</span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full rounded-full bg-primary transition-all duration-700 ease-out"
                  style={{ width: `${progress.percent}%` }}
                />
              </div>
            </div>

            {/* Stage outputs */}
            <div className="space-y-3">
              {outputs?.transcription && (
                <OutputCard title="تفريغ النص" icon="📝" time={outputs.transcription.time}>
                  <p
                    className="whitespace-pre-wrap text-sm leading-relaxed max-h-[50vh] overflow-y-auto"
                    dir={(outputs.transcription as { language?: string }).language === "en" ? "ltr" : "rtl"}
                  >
                    {outputs.transcription.text}
                  </p>
                  {outputs.transcription.duration != null && (
                    <p className="mt-1 text-xs text-muted-foreground">
                      مدة الصوت: {Math.floor(outputs.transcription.duration / 60)}:{String(Math.round(outputs.transcription.duration % 60)).padStart(2, "0")} دقيقة
                    </p>
                  )}
                </OutputCard>
              )}

              {outputs?.summarization && (
                <OutputCard title="الملخص" icon="📋" time={outputs.summarization.time}>
                  <p className="text-sm leading-relaxed" dir="rtl">
                    {outputs.summarization.text}
                  </p>
                  {outputs.summarization.compression != null && (
                    <p className="mt-1 text-xs text-muted-foreground">
                      نسبة الضغط: {outputs.summarization.compression}%
                    </p>
                  )}
                </OutputCard>
              )}

              {outputs?.keywords && (
                <OutputCard title="الكلمات المفتاحية" icon="🏷️" time={outputs.keywords.time}>
                  {Array.isArray(outputs.keywords.matches) && outputs.keywords.matches.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {outputs.keywords.matches.map((m, i) => {
                        const label = typeof m === "string" ? m : m.keyword;
                        return (
                          <span
                            key={i}
                            className="inline-block rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary"
                          >
                            {label}
                          </span>
                        );
                      })}
                    </div>
                  ) : (
                    <p className="text-xs text-muted-foreground">لم يتم العثور على كلمات مفتاحية</p>
                  )}
                </OutputCard>
              )}

              {outputs?.diarization && (
                <OutputCard title="المتحدثين" icon="🎙️" time={outputs.diarization.time}>
                  <p className="text-sm">
                    عدد المتحدثين: {outputs.diarization.num_speakers}
                  </p>
                  {outputs.diarization.speakers && outputs.diarization.speakers.length > 0 && (
                    <div className="mt-1 flex flex-wrap gap-1.5">
                      {outputs.diarization.speakers.map((s, i) => (
                        <span key={i} className="inline-block rounded-full bg-blue-100 px-2.5 py-0.5 text-xs font-medium text-blue-700 dark:bg-blue-900 dark:text-blue-300">
                          {s}
                        </span>
                      ))}
                    </div>
                  )}
                </OutputCard>
              )}

              {outputs?.embedding && (
                <OutputCard title="التمثيلات الدلالية" icon="🧠" time={outputs.embedding.time}>
                  <p className="text-xs text-muted-foreground">
                    أبعاد المتجه: {outputs.embedding.dimensions}
                  </p>
                </OutputCard>
              )}
            </div>

            {progress.stage === "complete" && (
              <div className="rounded-md bg-emerald-50 p-3 text-center text-sm text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300">
                اكتملت المعالجة — جاري التحويل إلى صفحة الحلقة...
              </div>
            )}
          </div>
        )}

        {/* ── Upload / URL tabs (hidden while processing) ── */}
        {!loading && (
          <>
            <div className="flex gap-2">
              <button
                onClick={() => setTab("upload")}
                className={`rounded-md px-4 py-2 text-sm font-medium ${tab === "upload" ? "bg-primary text-primary-foreground" : "border hover:bg-accent"}`}
              >
                رفع ملف
              </button>
              <button
                onClick={() => setTab("url")}
                className={`rounded-md px-4 py-2 text-sm font-medium ${tab === "url" ? "bg-primary text-primary-foreground" : "border hover:bg-accent"}`}
              >
                رابط URL
              </button>
            </div>

            {tab === "upload" ? (
              <form onSubmit={handleUpload} className="space-y-4">
                <div className="space-y-2">
                  <label className="text-sm font-medium">عنوان الحلقة</label>
                  <input
                    type="text"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    className="w-full rounded-md border bg-background px-3 py-2 text-sm"
                    placeholder="اختياري"
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium">لغة الصوت / Audio language</label>
                  <select
                    value={language}
                    onChange={(e) => setLanguage(e.target.value as "auto" | "ar" | "en")}
                    className="w-full rounded-md border bg-background px-3 py-2 text-sm"
                  >
                    <option value="auto">تلقائي / Auto-detect</option>
                    <option value="ar">العربية (Arabic)</option>
                    <option value="en">English</option>
                  </select>
                  <p className="text-xs text-muted-foreground">
                    اختر &quot;تلقائي&quot; ليكتشف Whisper اللغة. للفيديوهات الإنجليزية، اختر English للحصول على ملخص إنجليزي.
                  </p>
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium">ملف الصوت</label>
                  <input
                    key={fileKey}
                    type="file"
                    accept="audio/*,video/*,.mp3,.wav,.m4a,.flac,.ogg,.opus,.aac,.wma,.amr,.aiff,.mp4,.m4v,.mov,.mkv,.webm,.avi,.3gp,.flv,.wmv,.mpg,.mpeg"
                    onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                    className="w-full text-sm"
                    required
                  />
                  <p className="text-xs text-muted-foreground">يدعم الصوت والفيديو (MP3, WAV, M4A, MP4, MOV, MKV, ...) — الحد الأقصى: 500 ميغابايت</p>
                </div>
                <button
                  type="submit"
                  disabled={!file}
                  className="w-full rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
                >
                  رفع ومعالجة
                </button>
              </form>
            ) : (
              <form onSubmit={handleUrl} className="space-y-4">
                <div className="space-y-2">
                  <label className="text-sm font-medium">عنوان الحلقة</label>
                  <input
                    type="text"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    className="w-full rounded-md border bg-background px-3 py-2 text-sm"
                    placeholder="اختياري"
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium">لغة الصوت / Audio language</label>
                  <select
                    value={language}
                    onChange={(e) => setLanguage(e.target.value as "auto" | "ar" | "en")}
                    className="w-full rounded-md border bg-background px-3 py-2 text-sm"
                  >
                    <option value="auto">تلقائي / Auto-detect</option>
                    <option value="ar">العربية (Arabic)</option>
                    <option value="en">English</option>
                  </select>
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium">رابط البودكاست</label>
                  <input
                    type="url"
                    value={url}
                    onChange={(e) => setUrl(e.target.value)}
                    className="w-full rounded-md border bg-background px-3 py-2 text-sm"
                    placeholder="https://youtube.com/watch?v=..."
                    dir="ltr"
                    required
                  />
                  <p className="text-xs text-muted-foreground">YouTube, Anghami, Apple Podcasts</p>
                </div>
                <button
                  type="submit"
                  disabled={!url}
                  className="w-full rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
                >
                  معالجة من الرابط
                </button>
              </form>
            )}
          </>
        )}
      </main>
    </div>
  );
}

/* ── Reusable card for stage output ────────────────────────── */

function OutputCard({
  title,
  icon,
  time,
  children,
}: {
  title: string;
  icon: string;
  time?: number;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border bg-card p-4 shadow-sm animate-in fade-in slide-in-from-bottom-2 duration-300">
      <div className="mb-2 flex items-center justify-between">
        <h3 className="flex items-center gap-1.5 text-sm font-semibold">
          <span>{icon}</span> {title}
        </h3>
        {time != null && (
          <span className="text-xs text-muted-foreground">{time}s</span>
        )}
      </div>
      {children}
    </div>
  );
}
