import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VerityAI — Video Forensics Workbench",
  description: "Local-first multi-engine video forensics platform for technical investigators.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
