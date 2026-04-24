/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      boxShadow: {
        glass: '0 10px 40px rgba(5, 10, 30, 0.45)',
      },
      colors: {
        panel: 'rgba(255, 255, 255, 0.08)',
      },
    },
  },
  plugins: [],
}

