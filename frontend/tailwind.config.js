/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        industrial: {
          bg: "rgb(var(--pf-bg) / <alpha-value>)",
          card: "rgb(var(--pf-card) / <alpha-value>)",
          cardHover: "rgb(var(--pf-card-hover) / <alpha-value>)",
          border: "rgb(var(--pf-border) / <alpha-value>)",
          borderActive: "rgb(var(--pf-border-active) / <alpha-value>)",
          textMain: "rgb(var(--pf-text-main) / <alpha-value>)",
          textMuted: "rgb(var(--pf-text-muted) / <alpha-value>)",
          normal: "#10B981",       // ISO 10816 Zone A/B Good (Emerald)
          warning: "#F59E0B",      // ISO 10816 Zone C Unsatisfactory (Amber)
          danger: "#EF4444",       // ISO 10816 Zone D Unacceptable (Red)
          accent: "#0D9488",       // Primary Precision Teal
          copilot: "#8B5CF6",      // AI Copilot Purple
        },
      },
      fontFamily: {
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
}
