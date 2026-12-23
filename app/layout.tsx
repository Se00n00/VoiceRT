/*
Root layout for the VoiceRT product page. Exports metadata and viewport
settings, preloads the bundled fonts, applies the saved theme before paint
and mounts the shared icon sprite around every route.
*/

import type { Metadata, Viewport } from "next";
import type { JSX, ReactNode } from "react";
import IconSprite from "@/components/IconSprite";
import { STORE_THEME } from "@/lib/site";
import "./site.css";
import "./scenes.css";

export const metadata: Metadata = {
  title: "VoiceRT — Speak. It thinks. It's done.",
  description:
    "VoiceRT is a local-first, real-time voice agent harness. A sub-second speech loop, 28 tools, three specialists and lasting memory — on your machine or your favourite cloud model.",
  applicationName: "VoiceRT",
  icons: {
    icon: [{ url: "/assets/img/favicon.svg", type: "image/svg+xml" }],
    apple: [{ url: "/assets/img/app-icon.png" }]
  },
  openGraph: {
    type: "website",
    title: "VoiceRT — Speak. It thinks. It's done.",
    description:
      "A real-time voice agent for one small machine. 28 tools, three specialists, lasting memory. Local-first, cloud-optional."
  },
  twitter: {
    card: "summary_large_image"
  }
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#FAFAEE"
};

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem(${JSON.stringify(
  STORE_THEME
)});if(t==="paper"||t==="midnight")document.documentElement.dataset.theme=t;}catch(e){}})();`;

interface RootLayoutProps {
  children: ReactNode;
}

/** Render the document shell shared by every route. */
export default function RootLayout({ children }: RootLayoutProps): JSX.Element {
  return (
    <html lang="en" data-theme="paper" suppressHydrationWarning>
      <head>
        <link
          rel="preload"
          href="/assets/fonts/space-grotesk-latin.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
        <link
          rel="preload"
          href="/assets/fonts/jetbrains-mono-400.woff2"
          as="font"
          type="font/woff2"
          crossOrigin="anonymous"
        />
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
        {/* Make og:image absolute (https://your-domain/assets/img/og-card.png) once the Vercel domain is known */}
        <meta property="og:image" content="/assets/img/og-card.png" />
      </head>
      <body>
        <IconSprite />
        {children}
      </body>
    </html>
  );
}
