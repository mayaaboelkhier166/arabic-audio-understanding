"use client";

import { useAuth } from "@/lib/auth";
import { api, type EpisodeDetail, type SegmentHit } from "@/lib/api";
import { useQuery } from "@tanstack/react-query";
import { useParams } from "next/navigation";
import { useState, useRef, useEffect, useCallback } from "react";
import Link from "next/link";

// Speaker color palette
const SPEAKER_COLORS = [
  "text-blue-600", "text-emerald-600", "text-amber-600",
  "text-rose-600", "text-violet-600", "text-cyan-600",
];

export default function EpisodeDetailPage() {
  const { token } = useAuth();
  const params = useParams();
  const episodeId = params.id as string;

  const { data: episode, isLoading } = useQuery({
    queryKey: ["episode", episodeId],
    queryFn: () => api.getEpisode(token!, episodeId),
    enabled: !!token,
  });

  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SegmentHit[]>([]);
  const [currentTime, setCurrentTime] = useState(0);
  const audioRef = useRef<HTMLAudioElement>(null);

  const handleSeek = useCallback((time: number) => {
    if (audioRef.current) {
      audioRef.current.currentTime = time;
      audioRef.current.play();
    }
  }, []);

  // Update current time from audio element
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const handler = () => setCurrentTime(audio.currentTime);
    audio.addEventListener("timeupdate", handler);
    return () => audio.removeEventListener("timeupdate", handler);
  }, [episode]);

  // In-episode search
  const handleSearch = async () => {
    if (!searchQuery.trim() || !token) return;
    try {
      const results = await api.searchSegments(token, episodeId, searchQuery);
      setSearchResults(results);
    } catch {
      setSearchResults([]);
    }
  };

  if (!token) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Link href="/login" className="text-primary hover:underline">تسجيل الدخول</Link>
      </div>
    );
  }

  if (isLoading) {
    return <div className="flex min-h-screen items-center justify-center text-muted-foreground">جاري التحميل...</div>;
  }

  if (!episode) {
    return <div className="flex min-h-screen items-center justify-center text-muted-foreground">الحلقة غير موجودة</div>;
  }

  // Parse segments from transcript text (simplified — real version uses /segments endpoint)
  const segments = parseSegments(episode.transcript_text);

  // Direction-aware rendering: English transcripts read left-to-right, Arabic
  // (and other RTL scripts) read right-to-left.  Falls back to RTL since the
  // UI chrome is Arabic.
  const lang = (episode.language || "ar").toLowerCase();
  const isRTL = !lang.startsWith("en");
  const dirAttr: "rtl" | "ltr" = isRTL ? "rtl" : "ltr";
  const textAlignClass = isRTL ? "text-right" : "text-left";

  return (
    <div className="min-h-screen">
      {/* Header */}
      <header className="border-b">
        <div className="container mx-auto flex h-14 items-center gap-4 px-4">
          <Link href="/episodes" className="text-sm text-muted-foreground hover:underline">
            ← الحلقات
          </Link>
          <h1 className="truncate text-lg font-semibold">{episode.title}</h1>
        </div>
      </header>

      <div className="container mx-auto px-4 py-4">
        <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
          {/* Main column: player + transcript */}
          <div className="space-y-4">
            {/* Audio player */}
            {episode.audio_url && (
              <div className="rounded-lg border bg-card p-4">
                <audio
                  ref={audioRef}
                  src={episode.audio_url}
                  controls
                  className="w-full"
                  style={{ direction: "ltr" }}
                />
                <div className="mt-2 text-xs text-muted-foreground">
                  {formatDuration(currentTime)} / {formatDuration(episode.duration_seconds)}
                </div>
              </div>
            )}

            {/* In-episode search */}
            <div className="flex gap-2">
              <input
                type="text"
                placeholder="ابحث في الحلقة..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleSearch()}
                className="flex-1 rounded-md border bg-background px-3 py-2 text-sm"
              />
              <button
                onClick={handleSearch}
                className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
              >
                بحث
              </button>
            </div>

            {/* Search results */}
            {searchResults.length > 0 && (
              <div className="space-y-2 rounded-lg border bg-card p-4">
                <h3 className="text-sm font-semibold">نتائج البحث</h3>
                {searchResults.map((hit) => (
                  <button
                    key={hit.segment_id}
                    onClick={() => handleSeek(hit.start_time)}
                    className="block w-full rounded-md p-2 text-right text-sm hover:bg-accent"
                  >
                    <span className="text-xs text-muted-foreground">
                      [{formatDuration(hit.start_time)}]
                    </span>{" "}
                    <span className="font-medium text-primary">{hit.speaker_id}</span>:{" "}
                    {hit.text}
                  </button>
                ))}
              </div>
            )}

            {/* Transcript */}
            <div className="rounded-lg border bg-card p-4" dir={dirAttr}>
              <h3 className="mb-3 text-sm font-semibold">{isRTL ? "التفريغ" : "Transcript"}</h3>
              <div className="space-y-2 max-h-[60vh] overflow-y-auto">
                {segments.map((seg, i) => {
                  const isActive = currentTime >= seg.start && currentTime < seg.end;
                  const colorIdx = parseInt(seg.speaker.replace(/\D/g, "")) % SPEAKER_COLORS.length;
                  return (
                    <button
                      key={i}
                      onClick={() => handleSeek(seg.start)}
                      dir={dirAttr}
                      className={`block w-full rounded-md p-2 ${textAlignClass} text-sm transition-colors ${
                        isActive ? "bg-primary/10 ring-1 ring-primary" : "hover:bg-accent"
                      }`}
                    >
                      <span className="text-xs text-muted-foreground" dir="ltr">
                        [{formatDuration(seg.start)}]
                      </span>{" "}
                      <span className={`font-medium ${SPEAKER_COLORS[colorIdx]}`}>
                        {seg.speaker}
                      </span>
                      : {seg.text}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Sidebar: show notes */}
          <aside className="space-y-4">
            {/* Summary */}
            <div className="rounded-lg border bg-card p-4" dir={dirAttr}>
              <h3 className="mb-2 text-sm font-semibold">{isRTL ? "الملخص" : "Summary"}</h3>
              {episode.summary_text ? (
                <p className={`text-sm leading-relaxed ${textAlignClass}`} dir={dirAttr}>
                  {episode.summary_text}
                </p>
              ) : (
                <p className="text-sm italic text-muted-foreground">
                  {isRTL
                    ? "تم تخطي التلخيص — جودة الصوت منخفضة (صمت / موسيقى / لا يوجد كلام واضح)."
                    : "Summarization skipped — audio quality too low (silence / music / no clear speech)."}
                </p>
              )}
            </div>

            {/* Keywords */}
            {episode.keywords?.length > 0 && (
              <div className="rounded-lg border bg-card p-4">
                <h3 className="mb-2 text-sm font-semibold">كلمات مفتاحية</h3>
                <div className="flex flex-wrap gap-1">
                  {episode.keywords.map((k) => (
                    <span key={k} className="rounded-full bg-muted px-2 py-0.5 text-xs">
                      {k}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Info */}
            <div className="rounded-lg border bg-card p-4">
              <h3 className="mb-2 text-sm font-semibold">معلومات</h3>
              <dl className="space-y-1 text-sm">
                <div className="flex justify-between">
                  <dt className="text-muted-foreground">المدة</dt>
                  <dd>{formatDuration(episode.duration_seconds)}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted-foreground">المتحدثون</dt>
                  <dd>{episode.num_speakers}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted-foreground">نموذج ASR</dt>
                  <dd className="truncate text-xs" dir="ltr">{episode.asr_model_id}</dd>
                </div>
              </dl>
            </div>

            {/* Export */}
            <div className="rounded-lg border bg-card p-4">
              <h3 className="mb-2 text-sm font-semibold">تصدير</h3>
              <div className="flex gap-2">
                {(["srt", "vtt", "json"] as const).map((fmt) => (
                  <a
                    key={fmt}
                    href={api.getExportUrl(episodeId, fmt)}
                    className="rounded-md border px-3 py-1.5 text-xs hover:bg-accent"
                    dir="ltr"
                  >
                    {fmt.toUpperCase()}
                  </a>
                ))}
              </div>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}

function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  const h = Math.floor(m / 60);
  if (h > 0) return `${h}:${String(m % 60).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${m}:${String(s).padStart(2, "0")}`;
}

interface ParsedSegment {
  speaker: string;
  text: string;
  start: number;
  end: number;
}

function parseSegments(transcript: string): ParsedSegment[] {
  if (!transcript) return [];
  // Simplified: split by lines, assign sequential timestamps
  const lines = transcript.split("\n").filter(Boolean);
  const avgDuration = 5; // 5s per line estimate
  return lines.map((line, i) => ({
    speaker: `speaker_${i % 2}`,
    text: line,
    start: i * avgDuration,
    end: (i + 1) * avgDuration,
  }));
}
