import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "MMHD — Multimodal Humor Detection Research & Corpus Explorer",
  description:
    "Breaking the Subjectivity–Leakage Paradox in Conversational Multimodal Humor Detection across 7,289 validated video scenes, 12-stage pragmatic reasoning, and strict GroupKFold(video_id) evaluation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable}`} suppressHydrationWarning>
      <head suppressHydrationWarning>
        <meta name="color-scheme" content="light dark" />
        <script suppressHydrationWarning
          dangerouslySetInnerHTML={{
            __html: `try{var s=localStorage.getItem("color-scheme");document.querySelector('meta[name="color-scheme"]').content=s==="light"||s==="dark"?s:"light dark";}catch(e){}`,
          }}
        />
      </head>
      <body className="min-h-screen font-sans antialiased selection:bg-[var(--accent-teal-soft)] selection:text-[var(--accent-teal)]">
        {children}
      </body>
    </html>
  );
}
