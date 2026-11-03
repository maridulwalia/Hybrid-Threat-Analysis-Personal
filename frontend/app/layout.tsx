import type { Metadata } from 'next';
import './globals.css';
import { AppHeader } from '../components/AppHeader';
import { DegradedBanner } from '../components/DegradedBanner';

export const metadata: Metadata = {
  title: 'Hybrid Cyber Threat Analysis & Decision Support System',
  description: 'Enterprise Decision Support Dashboard for Network Intrusion Triage',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        <AppHeader />
        <DegradedBanner />
        <main style={{ flex: 1 }}>{children}</main>
      </body>
    </html>
  );
}
