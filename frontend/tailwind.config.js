/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        paper: '#EDF0F3', card: '#FFFFFF', ink: '#13202B', muted: '#5B6B79', line: '#D3DAE1',
        teal: { DEFAULT: '#0F6B6B', dark: '#0A4F4F', soft: '#DCEFEF' },
        amber: { DEFAULT: '#E3A32F', soft: '#FBF0D8' },
        danger: '#B3261E',
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', 'system-ui', 'sans-serif'],
        serif: ['"Source Serif 4"', 'Georgia', 'serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
}
