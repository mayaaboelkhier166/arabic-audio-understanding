import Link from "next/link";

export default function HomePage() {
  return (
    <div className="flex min-h-screen flex-col">
      {/* Hero */}
      <header className="border-b">
        <div className="container mx-auto flex h-16 items-center justify-between px-4">
          <h1 className="text-xl font-bold">ملخص البودكاست</h1>
          <nav className="flex gap-4">
            <Link href="/episodes" className="text-sm hover:underline">
              الحلقات
            </Link>
            <Link href="/login" className="text-sm hover:underline">
              تسجيل الدخول
            </Link>
          </nav>
        </div>
      </header>

      <main className="flex flex-1 flex-col items-center justify-center gap-8 px-4 py-20 text-center">
        <h2 className="text-4xl font-bold tracking-tight sm:text-5xl">
          افهم أي بودكاست عربي
          <br />
          <span className="text-primary">في ثوانٍ</span>
        </h2>
        <p className="max-w-xl text-lg text-muted-foreground">
          تحويل صوت البودكاست إلى نص، ملخص، وفهرس قابل للبحث — مع طوابع زمنية
          دقيقة ومتحدثين محددين.
        </p>
        <div className="flex gap-4">
          <Link
            href="/episodes/new"
            className="rounded-md bg-primary px-6 py-3 text-sm font-medium text-primary-foreground hover:bg-primary/90"
          >
            جرّب الآن
          </Link>
          <Link
            href="/episodes"
            className="rounded-md border px-6 py-3 text-sm font-medium hover:bg-accent"
          >
            تصفح الحلقات
          </Link>
        </div>
      </main>

      {/* Features */}
      <section className="border-t bg-muted/50 py-16">
        <div className="container mx-auto grid gap-8 px-4 sm:grid-cols-3">
          {[
            {
              title: "تفريغ صوتي دقيق",
              desc: "Whisper Large v3 مع تحسينات عربية — WER أقل من 10%",
            },
            {
              title: "ملخصات ذكية",
              desc: "ملخصات تلقائية مع كلمات مفتاحية وفصول محددة زمنيًا",
            },
            {
              title: "بحث دلالي",
              desc: "ابحث في المحتوى بالعربية وانتقل مباشرة إلى اللحظة المطلوبة",
            },
          ].map((f) => (
            <div key={f.title} className="rounded-lg border bg-card p-6">
              <h3 className="mb-2 font-semibold">{f.title}</h3>
              <p className="text-sm text-muted-foreground">{f.desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
