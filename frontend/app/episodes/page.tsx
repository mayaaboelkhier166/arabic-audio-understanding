"use client";

import { useAuth } from "@/lib/auth";
import { api, type EpisodeSummary } from "@/lib/api";
import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";

export default function EpisodesPage() {
  const { token, logout } = useAuth();
  const [search, setSearch] = useState("");

  const { data, isLoading } = useQuery({
    queryKey: ["episodes", search],
    queryFn: () => api.listEpisodes(token!, { limit: 50, q: search }),
    enabled: !!token,
  });

  if (!token) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <div className="text-center">
          <p className="mb-4 text-muted-foreground">يرجى تسجيل الدخول أولاً</p>
          <Link href="/login" className="text-primary hover:underline">
            تسجيل الدخول
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen">
      {/* Header */}
      <header className="border-b">
        <div className="container mx-auto flex h-16 items-center justify-between px-4">
          <h1 className="text-xl font-bold">الحلقات</h1>
          <div className="flex items-center gap-4">
            <Link
              href="/episodes/new"
              className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
            >
              + حلقة جديدة
            </Link>
            <button onClick={logout} className="text-sm text-muted-foreground hover:underline">
              خروج
            </button>
          </div>
        </div>
      </header>

      {/* Search */}
      <div className="container mx-auto px-4 py-4">
        <input
          type="text"
          placeholder="ابحث في الحلقات..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="w-full max-w-md rounded-md border bg-background px-3 py-2 text-sm"
        />
      </div>

      {/* Episode grid */}
      <main className="container mx-auto px-4 pb-8">
        {isLoading ? (
          <div className="py-20 text-center text-muted-foreground">جاري التحميل...</div>
        ) : !data?.episodes.length ? (
          <div className="py-20 text-center">
            <p className="text-muted-foreground">لا توجد حلقات بعد</p>
            <Link href="/episodes/new" className="mt-4 inline-block text-primary hover:underline">
              عالج أول بودكاست
            </Link>
          </div>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {data.episodes.map((ep: EpisodeSummary) => (
              <Link
                key={ep.episode_id}
                href={`/episodes/${ep.episode_id}`}
                className="group rounded-lg border bg-card p-4 transition-shadow hover:shadow-md"
              >
                <h3 className="font-semibold group-hover:text-primary">
                  {ep.title || "بدون عنوان"}
                </h3>
                <p className="mt-1 text-sm text-muted-foreground line-clamp-2">
                  {ep.summary_preview}
                </p>
                <div className="mt-3 flex items-center gap-2 text-xs text-muted-foreground">
                  <span>{formatDuration(ep.duration_seconds)}</span>
                  <span>·</span>
                  <span>{ep.num_speakers} متحدث</span>
                  <span>·</span>
                  <span>{new Date(ep.created_at).toLocaleDateString("ar")}</span>
                </div>
                {ep.keywords?.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {ep.keywords.slice(0, 4).map((k: string) => (
                      <span
                        key={k}
                        className="rounded-full bg-muted px-2 py-0.5 text-xs text-muted-foreground"
                      >
                        {k}
                      </span>
                    ))}
                  </div>
                )}
              </Link>
            ))}
          </div>
        )}
      </main>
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
