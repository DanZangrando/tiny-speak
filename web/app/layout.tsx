import type { Metadata } from "next";
import Link from "next/link";
import { Inter, Montserrat, Noto_Sans } from "next/font/google";
import "./globals.css";
import { ApiErrorBanner, AppDataProvider, PackageGate } from "@/components/AppData";
import { Logo } from "@/components/Logo";
import { MainNav, MobileNav, SectionTabs } from "@/components/Nav";
import { ExplorationBar, MissingNotice, ResultsBar } from "@/components/ResultsMode";
import { StatusStrip } from "@/components/StatusStrip";

const inter = Inter({ subsets: ["latin", "latin-ext"], variable: "--font-inter" });
const montserrat = Montserrat({ subsets: ["latin", "latin-ext"], weight: ["600", "700", "800"], variable: "--font-montserrat" });
// Cobertura IPA: ʃ ʒ ɲ ʁ (latin-ext) y θ (greek)
const noto = Noto_Sans({ subsets: ["latin", "latin-ext", "greek"], variable: "--font-noto" });

export const metadata: Metadata = {
  title: { default: "TinySpeak", template: "%s · TinySpeak" },
  description: "Modelo computacional de la conciencia fonológica y la adquisición de la lectura (es/fr/en).",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="es-AR" className={`${inter.variable} ${montserrat.variable} ${noto.variable}`}>
      <body className="min-h-screen">
        <AppDataProvider>
          <header className="sticky top-0 z-30 border-b backdrop-blur" style={{ borderColor: "var(--line)", background: "color-mix(in srgb, var(--bg) 90%, transparent)" }}>
            <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-2.5">
              <Link href="/" className="flex shrink-0 items-center gap-2">
                <Logo size={30} />
                <span className="font-display text-xl font-bold tracking-tight">TinySpeak</span>
              </Link>
              <MainNav />
              <div className="flex items-center gap-2">
                <StatusStrip />
                <MobileNav />
              </div>
            </div>
            <SectionTabs />
          </header>
          <ResultsBar />
          <ExplorationBar />
          <main className="mx-auto max-w-6xl px-4 py-8">
            <ApiErrorBanner />
            <MissingNotice />
            <PackageGate>{children}</PackageGate>
          </main>
          <footer className="border-t py-6 text-center text-xs text-muted" style={{ borderColor: "var(--line)" }}>
            TinySpeak · Pasantía de grado · Daniel Zangrando Lariccia
          </footer>
        </AppDataProvider>
      </body>
    </html>
  );
}
