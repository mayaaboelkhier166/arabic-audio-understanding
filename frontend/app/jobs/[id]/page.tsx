"use client";

import { useAuth } from "@/lib/auth";
import { api } from "@/lib/api";
import { useParams, useRouter } from "next/navigation";
import { useState, useEffect } from "react";
import Link from "next/link";

interface JobState {
  status: string;
  result?: { episode_id?: string };
  error?: string;
}

export default function JobPage() {
  const { token } = useAuth();
  const params = useParams();
  const router = useRouter();
  const jobId = params.id as string;

  const [job, setJob] = useState<JobState | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!token) return;

    // Use SSE for real-time updates
    const eventSource = new EventSource(api.getJobEvents(jobId));

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        setJob(data);

        if (data.status === "completed" && data.result?.episode_id) {
          // Redirect after a brief delay so user sees "completed"
          setTimeout(() => {
            router.push(`/episodes/${data.result.episode_id}`);
          }, 1500);
        }
      } catch {
        // ignore parse errors
      }
    };

    eventSource.onerror = () => {
      eventSource.close();
      // Fallback to polling
      const interval = setInterval(async () => {
        try {
          const data = await api.getJob(token, jobId);
          setJob(data as unknown as JobState);
          if (data.status === "completed" || data.status === "failed") {
            clearInterval(interval);
            const result = data.result as { episode_id?: string } | undefined;
            if (data.status === "completed" && result?.episode_id) {
              setTimeout(() => router.push(`/episodes/${result.episode_id}`), 1500);
            }
          }
        } catch {
          setError("فشل في جلب حالة المهمة");
          clearInterval(interval);
        }
      }, 2000);

      return () => clearInterval(interval);
    };

    return () => {
      eventSource.close();
    };
  }, [token, jobId, router]);

  const statusLabels: Record<string, string> = {
    pending: "في الانتظار",
    started: "جاري المعالجة",
    completed: "تم بنجاح",
    failed: "فشل",
  };

  const statusColors: Record<string, string> = {
    pending: "text-amber-600",
    started: "text-blue-600",
    completed: "text-emerald-600",
    failed: "text-destructive",
  };

  return (
    <div className="min-h-screen">
      <header className="border-b">
        <div className="container mx-auto flex h-14 items-center gap-4 px-4">
          <Link href="/episodes" className="text-sm text-muted-foreground hover:underline">← الحلقات</Link>
          <h1 className="text-lg font-semibold">تقدم المهمة</h1>
        </div>
      </header>

      <main className="container mx-auto max-w-lg px-4 py-8">
        <div className="rounded-lg border bg-card p-6">
          <div className="mb-4">
            <p className="text-sm text-muted-foreground">معرف المهمة</p>
            <p className="font-mono text-sm" dir="ltr">{jobId}</p>
          </div>

          {error ? (
            <div className="rounded-md bg-destructive/10 p-3 text-sm text-destructive">{error}</div>
          ) : job ? (
            <div className="space-y-4">
              <div>
                <p className="text-sm text-muted-foreground">الحالة</p>
                <p className={`text-lg font-semibold ${statusColors[job.status] || ""}`}>
                  {statusLabels[job.status] || job.status}
                </p>
              </div>

              {job.status === "started" && (
                <div className="space-y-2">
                  <div className="flex items-center gap-2 text-sm text-muted-foreground">
                    <div className="h-2 w-2 animate-pulse rounded-full bg-blue-500" />
                    جاري المعالجة — سيتم التحويل تلقائيًا عند الانتهاء
                  </div>
                </div>
              )}

              {job.status === "failed" && job.error && (
                <div className="rounded-md bg-destructive/10 p-3 text-sm text-destructive">
                  {job.error}
                </div>
              )}
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">جاري تحميل حالة المهمة...</p>
          )}
        </div>
      </main>
    </div>
  );
}
