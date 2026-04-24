import { useCallback, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import {
  BarChart3,
  BrainCircuit,
  FileAudio,
  Loader2,
  MessageSquareText,
  Search,
  Sparkles,
} from 'lucide-react'
import { useDropzone } from 'react-dropzone'
import {
  Bar,
  BarChart,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { jsPDF } from 'jspdf'

const API_BASE_URL = 'http://127.0.0.1:8000'
const TAB_STYLES = 'rounded-xl px-4 py-2 text-sm font-medium transition'

function App() {
  const [activeTab, setActiveTab] = useState('dashboard')
  const [transcript, setTranscript] = useState('')
  const [privacyMode, setPrivacyMode] = useState(false)
  const [query, setQuery] = useState('')
  const [analysisLoading, setAnalysisLoading] = useState(false)
  const [audioLoading, setAudioLoading] = useState(false)
  const [searchLoading, setSearchLoading] = useState(false)
  const [analyticsLoading, setAnalyticsLoading] = useState(false)
  const [analysisError, setAnalysisError] = useState('')
  const [searchError, setSearchError] = useState('')
  const [analyticsError, setAnalyticsError] = useState('')
  const [uploadedFileName, setUploadedFileName] = useState('')
  const [analysisResult, setAnalysisResult] = useState(null)
  const [searchResult, setSearchResult] = useState('')
  const [analytics, setAnalytics] = useState({
    sentiment_distribution: { positive: 0, negative: 0 },
    call_volume: [],
    sentiment_trends: [],
    common_issues: [],
    total_calls: 0,
  })

  const sentimentStyles = useMemo(() => {
    const sentiment = analysisResult?.sentiment?.toLowerCase() || ''
    if (sentiment.startsWith('positive')) {
      return 'bg-emerald-500/20 text-emerald-300 border-emerald-400/40'
    }
    if (sentiment.startsWith('negative')) {
      return 'bg-rose-500/20 text-rose-300 border-rose-400/40'
    }
    return 'bg-slate-500/20 text-slate-300 border-slate-400/40'
  }, [analysisResult])

  const fetchAnalytics = async () => {
    setAnalyticsLoading(true)
    setAnalyticsError('')
    try {
      const response = await fetch(`${API_BASE_URL}/analytics`)
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to load analytics.')
      }
      setAnalytics(data)
    } catch (error) {
      setAnalyticsError(error.message || 'Unexpected error loading trends.')
    } finally {
      setAnalyticsLoading(false)
    }
  }

  const handleAnalyze = async () => {
    if (!transcript.trim()) {
      setAnalysisError('Please paste a transcript before processing.')
      return
    }

    setAnalysisLoading(true)
    setAnalysisError('')

    try {
      const response = await fetch(`${API_BASE_URL}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ transcript, privacy_mode: privacyMode }),
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to process transcript.')
      }
      setAnalysisResult(data)
    } catch (error) {
      setAnalysisError(error.message || 'Unexpected error while analyzing.')
    } finally {
      setAnalysisLoading(false)
    }
  }

  const handleAudioUpload = useCallback(async (audioFile) => {
    setAudioLoading(true)
    setAnalysisError('')
    setUploadedFileName(audioFile.name)

    const payload = new FormData()
    payload.append('file', audioFile)
    payload.append('privacy_mode', String(privacyMode))

    try {
      const response = await fetch(`${API_BASE_URL}/upload-audio`, {
        method: 'POST',
        body: payload,
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Audio transcription failed.')
      }

      setTranscript(data.transcript || '')
      setAnalysisResult(data)
    } catch (error) {
      setAnalysisError(error.message || 'Unexpected error while transcribing.')
    } finally {
      setAudioLoading(false)
    }
  }, [privacyMode])

  const onDrop = useCallback(
    (acceptedFiles) => {
      const [file] = acceptedFiles
      if (!file) return
      handleAudioUpload(file)
    },
    [handleAudioUpload],
  )

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    multiple: false,
    accept: {
      'audio/mpeg': ['.mp3'],
      'audio/wav': ['.wav'],
      'audio/x-m4a': ['.m4a'],
      'audio/mp4': ['.m4a'],
    },
  })

  const handleSearch = async () => {
    if (!query.trim()) {
      setSearchError('Ask a question to generate insights.')
      return
    }

    setSearchLoading(true)
    setSearchError('')

    try {
      const response = await fetch(`${API_BASE_URL}/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Search request failed.')
      }
      setSearchResult(data.answer)
    } catch (error) {
      setSearchError(error.message || 'Unexpected error while searching.')
    } finally {
      setSearchLoading(false)
    }
  }

  const exportPdfReport = () => {
    const doc = new jsPDF()
    const generatedAt = new Date().toLocaleString()
    const actionItems = analysisResult?.action_items || []
    const topIssue = analytics.common_issues?.length
      ? [...analytics.common_issues].sort((a, b) => b.count - a.count)[0]
      : null

    doc.setFontSize(18)
    doc.text('AI Call Analytics Report', 14, 18)
    doc.setFontSize(11)
    doc.text(`Generated: ${generatedAt}`, 14, 26)
    doc.text(`Total Calls: ${analytics.total_calls}`, 14, 33)
    doc.text(
      `Sentiment Split: +${analytics.sentiment_distribution.positive} / -${analytics.sentiment_distribution.negative}`,
      14,
      40,
    )

    if (topIssue) {
      doc.text(`Top Common Issue: ${topIssue.issue} (${topIssue.count})`, 14, 47)
    }

    let y = 58
    doc.setFontSize(13)
    doc.text('Latest Analysis Snapshot', 14, y)
    y += 8
    doc.setFontSize(11)
    doc.text(`Summary: ${analysisResult?.summary || 'No analysis available.'}`, 14, y, {
      maxWidth: 180,
    })
    y += 18
    doc.text(`Sentiment: ${analysisResult?.sentiment || 'N/A'}`, 14, y)
    y += 10
    doc.text('Suggested Next Steps:', 14, y)
    y += 7
    const steps = actionItems.length ? actionItems : ['No action items found.']
    steps.forEach((item) => {
      doc.text(`- ${item}`, 16, y, { maxWidth: 175 })
      y += 7
    })

    doc.save('ai-call-analytics-report.pdf')
  }

  return (
    <main className="mx-auto min-h-screen max-w-6xl px-4 py-8 text-slate-100 md:px-8 md:py-12">
      <header className="mb-8 flex items-center gap-3">
        <div className="rounded-2xl border border-white/20 bg-white/10 p-3 backdrop-blur-xl">
          <BrainCircuit className="h-6 w-6 text-indigo-200" />
        </div>
        <div>
          <h1 className="text-2xl font-semibold tracking-tight md:text-3xl">
            AI Call Analytics Engine
          </h1>
          <p className="text-sm text-slate-300">
            Smart transcript analysis and retrieval-powered business insights
          </p>
        </div>
      </header>

      <section className="mb-6 inline-flex gap-2 rounded-2xl border border-slate-700/70 bg-slate-900/70 p-2 shadow-glass backdrop-blur-xl">
        <button
          type="button"
          onClick={() => setActiveTab('dashboard')}
          className={`${TAB_STYLES} ${
            activeTab === 'dashboard'
              ? 'bg-indigo-400/30 text-indigo-100'
              : 'text-slate-300 hover:bg-white/10'
          }`}
        >
          Dashboard
        </button>
        <button
          type="button"
          onClick={() => {
            setActiveTab('trends')
            if (!analytics.call_volume.length && !analyticsLoading) {
              fetchAnalytics()
            }
          }}
          className={`${TAB_STYLES} ${
            activeTab === 'trends'
              ? 'bg-cyan-400/30 text-cyan-100'
              : 'text-slate-300 hover:bg-white/10'
          }`}
        >
          Analytics Dashboard
        </button>
      </section>

      {activeTab === 'dashboard' ? (
        <>
          <section className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-3xl border border-slate-700/70 bg-slate-900/70 p-6 shadow-glass backdrop-blur-xl">
              <div className="mb-4 flex items-center gap-2">
                <MessageSquareText className="h-5 w-5 text-cyan-200" />
                <h2 className="text-lg font-medium">New Analysis</h2>
              </div>
              <label className="mb-4 flex items-center justify-between rounded-xl border border-white/20 bg-black/20 px-4 py-3 text-sm">
                <span className="font-medium text-slate-100">Privacy Mode</span>
                <button
                  type="button"
                  onClick={() => setPrivacyMode((current) => !current)}
                  className={`relative inline-flex h-6 w-11 items-center rounded-full transition ${
                    privacyMode ? 'bg-cyan-400/70' : 'bg-slate-600'
                  }`}
                >
                  <span
                    className={`inline-block h-5 w-5 transform rounded-full bg-white transition ${
                      privacyMode ? 'translate-x-5' : 'translate-x-1'
                    }`}
                  />
                </button>
              </label>

              <div
                {...getRootProps()}
                className={`mb-4 cursor-pointer rounded-2xl border border-dashed p-4 text-sm transition ${
                  isDragActive
                    ? 'border-cyan-300/80 bg-cyan-400/20'
                    : 'border-white/25 bg-black/20 hover:border-cyan-300/50'
                }`}
              >
                <input {...getInputProps()} />
                <div className="flex items-center gap-3">
                  {audioLoading ? (
                    <Loader2 className="h-5 w-5 animate-spin text-cyan-200" />
                  ) : (
                    <FileAudio className="h-5 w-5 text-cyan-200" />
                  )}
                  <div>
                    <p className="font-medium text-slate-100">
                      {audioLoading
                        ? 'Transcribing...'
                        : 'File Upload (Drag & Drop)'}
                    </p>
                    <p className="text-xs text-slate-400">
                      Drop .mp3, .wav, .m4a or click to browse
                    </p>
                    {uploadedFileName ? (
                      <p className="mt-1 text-xs text-slate-300">
                        Latest file: {uploadedFileName}
                      </p>
                    ) : null}
                  </div>
                </div>
              </div>

              <textarea
                value={transcript}
                onChange={(event) => setTranscript(event.target.value)}
                placeholder="Paste call transcript here..."
                className="h-56 w-full resize-none rounded-2xl border border-white/20 bg-black/20 p-4 text-sm text-slate-100 outline-none transition placeholder:text-slate-400 focus:border-indigo-300/70"
              />

              {analysisError ? (
                <p className="mt-3 text-sm text-rose-300">{analysisError}</p>
              ) : null}

              <button
                type="button"
                onClick={handleAnalyze}
                disabled={analysisLoading || audioLoading}
                className="mt-4 inline-flex items-center gap-2 rounded-xl border border-indigo-300/40 bg-indigo-400/20 px-5 py-2.5 text-sm font-medium text-indigo-100 transition hover:bg-indigo-400/30 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {analysisLoading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                Process
              </button>
            </div>

            <div className="rounded-3xl border border-slate-700/70 bg-slate-900/70 p-6 shadow-glass backdrop-blur-xl">
              <div className="mb-4 flex items-center gap-2">
                <Sparkles className="h-5 w-5 text-violet-200" />
                <h2 className="text-lg font-medium">Live Result</h2>
              </div>

              {analysisResult ? (
                <div className="space-y-4">
                  <motion.article
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.45 }}
                    className="rounded-2xl border border-white/20 bg-black/20 p-4"
                  >
                    <h3 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-300">
                      Summary
                    </h3>
                    <p className="text-sm leading-relaxed text-slate-100">
                      {analysisResult.summary}
                    </p>
                  </motion.article>

                  <motion.article
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.55 }}
                    className="rounded-2xl border border-white/20 bg-black/20 p-4"
                  >
                    <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-300">
                      Sentiment
                    </h3>
                    <span
                      className={`inline-flex rounded-full border px-3 py-1 text-xs font-semibold ${sentimentStyles}`}
                    >
                      {analysisResult.sentiment}
                    </span>
                  </motion.article>

                  <motion.article
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.65 }}
                    className="rounded-2xl border border-cyan-300/30 bg-cyan-500/10 p-4"
                  >
                    <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-cyan-200">
                      Suggested Next Steps
                    </h3>
                    {analysisResult.action_items?.length ? (
                      <ul className="space-y-2 text-sm text-slate-100">
                        {analysisResult.action_items.map((item, index) => (
                          <li key={`${item}-${index}`}>- {item}</li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-sm text-slate-300">No action items found.</p>
                    )}
                  </motion.article>
                </div>
              ) : (
                <p className="rounded-2xl border border-dashed border-white/20 bg-black/20 p-4 text-sm text-slate-400">
                  Run a transcript analysis to view summary and sentiment cards.
                </p>
              )}
            </div>
          </section>

          <section className="mt-6 rounded-3xl border border-slate-700/70 bg-slate-900/70 p-6 shadow-glass backdrop-blur-xl">
            <div className="mb-4 flex items-center gap-2">
              <Search className="h-5 w-5 text-cyan-200" />
              <h2 className="text-lg font-medium">Global AI Insights</h2>
            </div>

            <div className="flex flex-col gap-3 md:flex-row">
              <input
                type="text"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="What are the recurring issues?"
                className="w-full rounded-xl border border-white/20 bg-black/20 px-4 py-2.5 text-sm text-slate-100 outline-none transition placeholder:text-slate-400 focus:border-cyan-300/70"
              />
              <button
                type="button"
                onClick={handleSearch}
                disabled={searchLoading}
                className="inline-flex items-center justify-center gap-2 rounded-xl border border-cyan-300/40 bg-cyan-400/20 px-5 py-2.5 text-sm font-medium text-cyan-100 transition hover:bg-cyan-400/30 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {searchLoading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Search className="h-4 w-4" />
                )}
                Ask
              </button>
            </div>

            {searchError ? (
              <p className="mt-3 text-sm text-rose-300">{searchError}</p>
            ) : null}
            {searchResult ? (
              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45 }}
                className="mt-4 rounded-2xl border border-white/20 bg-black/20 p-4"
              >
                <p className="text-sm leading-relaxed text-slate-100">{searchResult}</p>
              </motion.div>
            ) : null}
          </section>
        </>
      ) : (
        <section className="grid gap-6 lg:grid-cols-2">
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
            className="rounded-3xl border border-slate-700/70 bg-slate-900/70 p-6 shadow-glass backdrop-blur-xl"
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sparkles className="h-5 w-5 text-emerald-200" />
                <h2 className="text-lg font-medium">Sentiment Trends (7 Days)</h2>
              </div>
              <span className="rounded-full border border-white/20 bg-black/20 px-3 py-1 text-xs text-slate-300">
                Total Calls: {analytics.total_calls}
              </span>
            </div>

            {analyticsLoading ? (
              <div className="flex h-72 items-center justify-center">
                <Loader2 className="h-6 w-6 animate-spin text-slate-300" />
              </div>
            ) : (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={analytics.sentiment_trends}>
                    <XAxis dataKey="date" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                    <YAxis stroke="#94a3b8" allowDecimals={false} />
                    <Tooltip
                      contentStyle={{
                        background: '#09090bcc',
                        border: '1px solid rgba(71,85,105,0.8)',
                        borderRadius: '12px',
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="positive"
                      stroke="#22c55e"
                      strokeWidth={2.5}
                      dot={{ r: 3 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="negative"
                      stroke="#ef4444"
                      strokeWidth={2.5}
                      dot={{ r: 3 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="rounded-3xl border border-slate-700/70 bg-slate-900/70 p-6 shadow-glass backdrop-blur-xl"
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <BarChart3 className="h-5 w-5 text-cyan-200" />
                <h2 className="text-lg font-medium">Common Issues</h2>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={fetchAnalytics}
                  disabled={analyticsLoading}
                  className="rounded-lg border border-cyan-300/40 bg-cyan-400/20 px-3 py-1 text-xs text-cyan-100 transition hover:bg-cyan-400/30 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  Refresh
                </button>
                <button
                  type="button"
                  onClick={exportPdfReport}
                  className="rounded-lg border border-slate-500/70 bg-slate-700/60 px-3 py-1 text-xs text-slate-100 transition hover:bg-slate-600/70"
                >
                  Export to PDF
                </button>
              </div>
            </div>

            {analyticsLoading ? (
              <div className="flex h-72 items-center justify-center">
                <Loader2 className="h-6 w-6 animate-spin text-slate-300" />
              </div>
            ) : (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={analytics.common_issues}>
                    <XAxis dataKey="issue" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                    <YAxis stroke="#94a3b8" allowDecimals={false} />
                    <Tooltip
                      contentStyle={{
                        background: '#09090bcc',
                        border: '1px solid rgba(71,85,105,0.8)',
                        borderRadius: '12px',
                      }}
                    />
                    <Bar dataKey="count" fill="#38bdf8" radius={[8, 8, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
            {analyticsError ? (
              <p className="mt-3 text-sm text-rose-300">{analyticsError}</p>
            ) : null}
          </motion.div>
        </section>
      )}
    </main>
  )
}

export default App
