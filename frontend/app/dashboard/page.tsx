"use client";

import { useAuth } from "@/lib/auth";
import { api } from "@/lib/api";
import { useQuery } from "@tanstack/react-query";
import Link from "next/link";

export default function DashboardPage() {
  const { token, username, tier, logout } = useAuth();

  const { data: quota } = useQuery({
    queryKey: ["quota"],
    queryFn: () => api.getQuota(token!),
    enabled: !!token,
  });

  if (!token) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Link href="/login" className="text-primary hover:underline">تسجيل الدخول</Link>
      </div>
    );
  }

  const tierLabels: Record<string, string> = {
    free: "مجاني",
    pro: "احترافي",
    enterprise: "مؤسسي",
  };

  return (
    <div className="min-h-screen">
      <header className="border-b">
        <div className="container mx-auto flex h-14 items-center justify-between px-4">
          <h1 className="text-lg font-semibold">لوحة التحكم</h1>
          <button onClick={logout} className="text-sm text-muted-foreground hover:underline">خروج</button>
        </div>
      </header>

      <main className="container mx-auto max-w-2xl px-4 py-8 space-y-6">
        {/* User info */}
        <div className="rounded-lg border bg-card p-6">
          <h2 className="mb-2 text-lg font-semibold">الحساب</h2>
          <dl className="space-y-1 text-sm">
            <div className="flex justify-between">
              <dt className="text-muted-foreground">اسم المستخدم</dt>
              <dd dir="ltr">{username}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-muted-foreground">المستوى</dt>
              <dd className="font-medium">{tierLabels[tier || "free"] || tier}</dd>
            </div>
          </dl>
        </div>

        {/* Quota */}
        <div className="rounded-lg border bg-card p-6">
          <h2 className="mb-4 text-lg font-semibold">استخدام اليوم</h2>
          {quota ? (
            <div className="space-y-4">
              <div>
                <div className="mb-1 flex justify-between text-sm">
                  <span>الحلقات</span>
                  <span>{quota.used_episodes} / {quota.limit_episodes}</span>
                </div>
                <div className="h-2 rounded-full bg-muted">
                  <div
                    className="h-2 rounded-full bg-primary transition-all"
                    style={{ width: `${Math.min(100, (quota.used_episodes / quota.limit_episodes) * 100)}%` }}
                  />
                </div>
              </div>
              <div>
                <div className="mb-1 flex justify-between text-sm">
                  <span>ثواني الصوت</span>
                  <span>{Math.round(quota.used_seconds)} / {quota.limit_seconds}</span>
                </div>
                <div className="h-2 rounded-full bg-muted">
                  <div
                    className="h-2 rounded-full bg-primary transition-all"
                    style={{ width: `${Math.min(100, (quota.used_seconds / quota.limit_seconds) * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">جاري التحميل...</p>
          )}
        </div>

        {/* Quick actions */}
        <div className="rounded-lg border bg-card p-6">
          <h2 className="mb-4 text-lg font-semibold">إجراءات سريعة</h2>
          <div className="flex gap-3">
            <Link
              href="/episodes/new"
              className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
            >
              حلقة جديدة
            </Link>
            <Link
              href="/episodes"
              className="rounded-md border px-4 py-2 text-sm font-medium hover:bg-accent"
            >
              تصفح الحلقات
            </Link>
          </div>
        </div>
      </main>
    </div>
  );
}
