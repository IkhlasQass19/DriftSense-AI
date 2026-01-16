import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DriftSense AI | Engine health monitor",
  description:
    "Historical sensor replay, multivariate early warnings and remaining useful life.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
