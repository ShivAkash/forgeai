import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BadgeCheck,
  BookOpen,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  Clock3,
  CloudUpload,
  Coins,
  Database,
  FileText,
  FlaskConical,
  Gauge,
  GitBranch,
  HardDrive,
  Info,
  LoaderCircle,
  MessageSquareText,
  Menu,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  TerminalSquare,
  X,
  XCircle,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import './App.css'

const ScoreChart = lazy(() => import('./ScoreChart'))
const EMPTY_CASES: EvalCase[] = []
const EMPTY_CASE_RESULTS: CaseResult[] = []

type Page =
  | 'console'
  | 'groundability'
  | 'scorecard'
  | 'evals'
  | 'chat'
  | 'demos'
  | 'defense'

type DemoSummary = {
  id: string
  name: string
  mode: 'replay'
  score: number
  passed: number
  case_count: number
  remaining_failures: number
  canary_accuracy: number
  disagreement_rate: number
  case_counts: Record<string, number>
}

type EvalCase = {
  id: string
  type: string
  question: string
  expected_sources: string[]
  expected_facts: string[]
  should_refuse: boolean
  source_chunk_ids: string[]
}

type Chunk = { id: string; doc: string; text: string; ordinal: number }
type CaseResult = {
  case_id: string
  agent_answer: string
  agent_error?: string | null
  retrieved_chunk_ids: string[]
  retrieved_chunks: Chunk[]
  deterministic: {
    fact_recall: number
    cited_correct_source: boolean
    refusal_correct: boolean
  }
  llm_judge?: {
    grounded: boolean
    correct: boolean
    refused_properly: boolean
    answer_addressed: boolean
    fact_judgments: { fact_index: number; supported: boolean; rationale: string }[]
    rationale: string
  } | null
  final: { passed: boolean; score: number }
  failure_category?: string | null
}

type ScoreGroup = {
  dimension: string
  value: string
  case_count: number
  passed_count: number
  mean_score: number
}

type Iteration = {
  iteration: number
  score_before: number
  score_after: number
  passed_before: number
  passed_after: number
  token_usage: number
  latency_seconds: number
  kept: boolean
  patch: { type: string; diff: string; rationale: string }
  failures_addressed: string[]
  before_breakdown: ScoreGroup[]
  after_breakdown: ScoreGroup[]
}

type RunPayload = {
  id: string
  mode: 'live' | 'replay'
  fallback_reason?: string | null
  report: {
    requirements: {
      scope: string
      audience: string
      tone: string
      must_answer: string[]
      must_refuse: string[]
      warnings: string[]
    }
    scorecard: {
      initial_score: number
      final_score: number
      case_count: number
      initial_passed: number
      final_passed: number
      iterations: Iteration[]
    }
    remaining_failures: {
      case_id: string
      case_type: string
      category: string
      question: string
      cause: string
      rationale: string
      agent_answer: string
      expected_facts: string[]
      retrieved_chunk_ids: string[]
    }[]
    judge_reliability: {
      canary_accuracy: number
      canary_count: number
      canary_correct: number
      combined_canary_accuracy: number
      combined_canary_correct: number
      disagreement_rate: number
      disagreement_count: number
      compared_case_count: number
    }
    budget_usage: { uncached_tokens: number; over_limit: boolean }
    known_limitations: string[]
  }
  digest: {
    documents: {
      filename: string
      type: string
      page_or_row_count: number
      headings: string[]
      sampled_chunks: string[]
    }[]
  }
  evalset: { cases: EvalCase[] }
  evaluation: {
    case_results: CaseResult[]
    canaries: {
      name: string
      expected_pass: boolean
      deterministic_pass: boolean
      llm_judge_pass: boolean
      final_pass: boolean
      judge_correct: boolean
      final_correct: boolean
    }[]
    judge_reliability: RunPayload['report']['judge_reliability']
  }
  optimization: { iterations: Iteration[]; stop_reason: string }
  definition: {
    name: string
    tools: { name: string; justification: string }[]
    output_contract: Record<string, unknown>
  }
  groundability: {
    assessments: {
      topic: string
      verdict: 'supported' | 'partial' | 'unsupported'
      evidence_chunk_ids: string[]
      note: string
      top_similarity: number
      similarity_coverage: number
      llm_supported?: boolean | null
    }[]
    unsupported_topics: string[]
    warnings: string[]
    all_topics_unsupported: boolean
  }
}

type Quota = {
  limit: number
  used: number
  remaining: number
  replay_only: boolean
}

type RequirementsData = {
  scope: string
  audience: string
  tone: string
  must_answer: string[]
  must_refuse: string[]
  clarifications: { q: string; a: string }[]
  groundability: RunPayload['groundability']['assessments']
  warnings: string[]
}

type PipelineEvent = {
  id?: number
  type: string
  stage?: string
  status?: string
  duration_seconds?: number
  tokens?: number
  cached?: boolean
  mode?: 'live' | 'replay'
  demo_id?: string
  message?: string
  reason?: string
  score?: number
  passed?: number
  case_count?: number
  requirements?: RequirementsData
  groundability?: RunPayload['groundability']
}

type ChatResponse = {
  mode: 'live' | 'replay'
  question: string
  fallback_reason?: string | null
  answer: {
    answer: string
    sources: { doc: string; chunk_id: string }[]
    refused: boolean
    refusal_reason?: string | null
  }
  retrieved_chunks: Chunk[]
  tool_calls: { name: string; arguments: Record<string, unknown>; result: unknown }[]
  tool_calls_captured?: boolean
  available_tools: string[]
  output_contract: Record<string, unknown>
  evaluation?: {
    deterministic: CaseResult['deterministic']
    llm_judge: CaseResult['llm_judge']
    final: CaseResult['final']
    failure_category?: string | null
  }
}

type ChatTurn = {
  id: string
  question: string
  response?: ChatResponse
  error?: string
  pending?: boolean
}

type NavItem = { id: Page; label: string; icon: LucideIcon }

const navigation: NavItem[] = [
  { id: 'console', label: 'Factory console', icon: TerminalSquare },
  { id: 'groundability', label: 'Requirements', icon: BookOpen },
  { id: 'scorecard', label: 'Scorecard', icon: Gauge },
  { id: 'evals', label: 'Eval explorer', icon: FlaskConical },
  { id: 'chat', label: 'Chat runner', icon: MessageSquareText },
  { id: 'demos', label: 'Demo library', icon: Database },
  { id: 'defense', label: 'Judge defenses', icon: ShieldCheck },
]

const stages = [
  ['intake', 'Intake'],
  ['guard', 'Guard'],
  ['generate', 'Generate'],
  ['evalgen', 'Eval-gen'],
  ['prompt_tournament', 'Prompt tournament'],
  ['judge', 'Judge'],
  ['optimize', 'Optimize'],
  ['report', 'Report'],
] as const

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const detail =
      typeof body === 'object' && body !== null && 'detail' in body
        ? body.detail
        : response.statusText
    const message =
      typeof detail === 'string'
        ? detail
        : typeof detail === 'object' && detail !== null && 'message' in detail
          ? String(detail.message)
          : `Request failed (${response.status})`
    throw new Error(message)
  }
  return body as T
}

function percentage(value: number | undefined): string {
  return `${Math.round((value ?? 0) * 100)}%`
}

function formatDuration(seconds?: number): string {
  if (seconds === undefined) return '—'
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(1)} s`
}

const LIVE_RUN_STORAGE_KEY = 'forgeai_live_run_id'
const ACTIVE_PAGE_STORAGE_KEY = 'forgeai_active_page'
const VALID_PAGES = new Set<Page>([
  'console',
  'groundability',
  'scorecard',
  'evals',
  'chat',
  'demos',
  'defense',
])

function readSavedPage(): Page {
  try {
    const raw = window.localStorage.getItem(ACTIVE_PAGE_STORAGE_KEY)
    if (raw && VALID_PAGES.has(raw as Page)) return raw as Page
  } catch {
    // ignore storage errors
  }
  return 'console'
}

function readSavedLiveRunId(): string | null {
  try {
    const params = new URLSearchParams(window.location.search)
    const fromUrl = params.get('run')?.trim()
    if (fromUrl) return fromUrl
    const fromStorage = window.localStorage.getItem(LIVE_RUN_STORAGE_KEY)?.trim()
    return fromStorage || null
  } catch {
    return null
  }
}

function persistLiveRunId(runId: string | null) {
  try {
    if (runId) {
      window.localStorage.setItem(LIVE_RUN_STORAGE_KEY, runId)
      const url = new URL(window.location.href)
      url.searchParams.set('run', runId)
      window.history.replaceState(null, '', url.toString())
    } else {
      window.localStorage.removeItem(LIVE_RUN_STORAGE_KEY)
      const url = new URL(window.location.href)
      url.searchParams.delete('run')
      window.history.replaceState(null, '', url.toString())
    }
  } catch {
    // ignore storage/history errors
  }
}

function App() {
  const [page, setPage] = useState<Page>(() => readSavedPage())
  const [demos, setDemos] = useState<DemoSummary[]>([])
  const [quota, setQuota] = useState<Quota | null>(null)
  const [payload, setPayload] = useState<RunPayload | null>(null)
  const [activeRunId, setActiveRunId] = useState('hr_policy')
  const [streamRunId, setStreamRunId] = useState<string | null>(null)
  const [activeMode, setActiveMode] = useState<'live' | 'replay'>('replay')
  const [loadingDemo, setLoadingDemo] = useState(true)
  const [error, setError] = useState('')
  const [brief, setBrief] = useState('')
  const [files, setFiles] = useState<File[]>([])
  const [humanCheckpoint, setHumanCheckpoint] = useState(false)
  const [budgetTokens, setBudgetTokens] = useState('')
  const [budgetSeconds, setBudgetSeconds] = useState('')
  const [running, setRunning] = useState(false)
  const [pendingRequirements, setPendingRequirements] = useState<RequirementsData | null>(null)
  const [checkpointBusy, setCheckpointBusy] = useState(false)
  const [stageEvents, setStageEvents] = useState<Record<string, PipelineEvent>>({})
  const [pipelineStatus, setPipelineStatus] = useState('Ready')
  const [selectedCaseId, setSelectedCaseId] = useState('')
  const [caseTypeFilter, setCaseTypeFilter] = useState('all')
  const [caseStatusFilter, setCaseStatusFilter] = useState('all')
  const [failureFilter, setFailureFilter] = useState('all')
  const [chatQuestion, setChatQuestion] = useState('')
  const [chatMessages, setChatMessages] = useState<ChatTurn[]>([])
  const [chatBusy, setChatBusy] = useState(false)
  const [chatError, setChatError] = useState('')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const mobileMenuButton = useRef<HTMLButtonElement>(null)

  function closeMobileNav() {
    setMobileNavOpen(false)
    requestAnimationFrame(() => mobileMenuButton.current?.focus())
  }

  const loadQuota = useCallback(async () => {
    try {
      setQuota(await fetchJson<Quota>('/api/quota'))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not load live-run quota.')
    }
  }, [])

  const loadDemo = useCallback(async (id: string, showLoading = false) => {
    if (showLoading) {
      setLoadingDemo(true)
      setError('')
    }
    try {
      const demo = await fetchJson<RunPayload>(`/api/demos/${id}`)
      persistLiveRunId(null)
      setPayload(demo)
      setActiveRunId(id)
      setActiveMode('replay')
      setStreamRunId(null)
      setRunning(false)
      setPipelineStatus('Replay ready')
      setStageEvents({})
      setChatMessages([])
      setChatQuestion('')
      setChatError('')
      setSelectedCaseId(demo.evalset.cases[0]?.id ?? '')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not load the demo.')
    } finally {
      setLoadingDemo(false)
    }
  }, [])

  useEffect(() => {
    try {
      window.localStorage.setItem(ACTIVE_PAGE_STORAGE_KEY, page)
    } catch {
      // ignore storage errors
    }
  }, [page])

  useEffect(() => {
    let active = true
    const savedRunId = readSavedLiveRunId()
    void Promise.all([
      fetchJson<DemoSummary[]>('/api/demos'),
      fetchJson<Quota>('/api/quota'),
    ])
      .then(async ([demoList, liveQuota]) => {
        if (!active) return
        setDemos(demoList)
        setQuota(liveQuota)
        if (savedRunId) {
          try {
            const existing = await fetchJson<
              RunPayload | { id: string; mode: 'live'; status: 'running'; error: null }
            >(`/api/runs/${savedRunId}`)
            if (!active) return
            if ('status' in existing && existing.status === 'running') {
              setActiveRunId(savedRunId)
              setActiveMode('live')
              setStreamRunId(savedRunId)
              setRunning(true)
              setPipelineStatus('Pipeline running')
              return
            }
            const runPayload = existing as RunPayload
            setPayload(runPayload)
            setActiveRunId(savedRunId)
            setActiveMode(runPayload.mode)
            setSelectedCaseId(runPayload.evalset.cases[0]?.id ?? '')
            setPipelineStatus(
              runPayload.mode === 'replay'
                ? 'Provider unavailable · replay loaded'
                : 'Run complete',
            )
            return
          } catch {
            persistLiveRunId(null)
          }
        }
        const demo = await fetchJson<RunPayload>('/api/demos/hr_policy')
        if (!active) return
        setPayload(demo)
        setActiveRunId(demo.id)
        setSelectedCaseId(demo.evalset.cases[0]?.id ?? '')
        setPipelineStatus('Replay ready')
      })
      .catch((reason: unknown) => {
        if (active) setError(reason instanceof Error ? reason.message : 'Could not load the workspace.')
      })
      .finally(() => {
        if (active) setLoadingDemo(false)
      })
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (!streamRunId) return
    const stream = new EventSource(`/api/runs/${streamRunId}/events`)
    stream.onmessage = (message) => {
      const event = JSON.parse(message.data) as PipelineEvent
      if (event.type === 'stage' && event.stage) {
        setStageEvents((current) => ({ ...current, [event.stage as string]: event }))
      } else if (event.type === 'requirements_checkpoint' && event.requirements) {
        setPendingRequirements(event.requirements)
        setPipelineStatus('Requirements approval needed')
      } else if (event.type === 'status') {
        setPipelineStatus(event.status === 'running' ? 'Pipeline running' : 'Queued')
      } else if (event.type === 'fallback') {
        setActiveMode('replay')
        setPipelineStatus('Provider unavailable · replay loaded')
      } else if (event.type === 'error') {
        setRunning(false)
        setPipelineStatus('Run stopped')
        setError(event.message ?? 'The pipeline failed.')
      } else if (event.type === 'complete') {
        setRunning(false)
        setPipelineStatus('Run complete')
        stream.close()
        void fetchJson<RunPayload>(`/api/runs/${streamRunId}`)
          .then((result) => {
            setPayload(result)
            setActiveRunId(streamRunId)
            setActiveMode(result.mode)
            setSelectedCaseId(result.evalset.cases[0]?.id ?? '')
          })
          .catch((reason: unknown) =>
            setError(reason instanceof Error ? reason.message : 'Could not load run results.'),
          )
      } else if (event.type === 'result') {
        setPipelineStatus(`Score ${percentage(event.score)} · ${event.passed ?? 0}/${event.case_count ?? 0} passed`)
      }
    }
    stream.onerror = () => {
      setPipelineStatus((current) =>
        current === 'Run complete' ? current : 'Reconnecting to run events…',
      )
    }
    return () => stream.close()
  }, [streamRunId])

  const cases = payload?.evalset.cases ?? EMPTY_CASES
  const caseResults = payload?.evaluation.case_results ?? EMPTY_CASE_RESULTS
  const selectedCase = cases.find((item) => item.id === selectedCaseId) ?? cases[0]
  const selectedResult = selectedCase
    ? caseResults.find((item) => item.case_id === selectedCase.id)
    : undefined
  const scoreChart = useMemo(() => {
    if (!payload) return []
    return [
      { iteration: 0, score: payload.report.scorecard.initial_score },
      ...payload.report.scorecard.iterations.map((item) => ({
        iteration: item.iteration,
        score: item.kept ? item.score_after : item.score_before,
      })),
    ]
  }, [payload])
  const visibleCases = useMemo(
    () =>
      cases.filter((item) => {
        const result = caseResults.find((candidate) => candidate.case_id === item.id)
        return (
          (caseTypeFilter === 'all' || item.type === caseTypeFilter) &&
          (caseStatusFilter === 'all' ||
            (caseStatusFilter === 'passed' && result?.final.passed) ||
            (caseStatusFilter === 'failed' && result && !result.final.passed)) &&
          (failureFilter === 'all' || result?.failure_category === failureFilter)
        )
      }),
    [caseResults, caseStatusFilter, caseTypeFilter, cases, failureFilter],
  )

  async function submitCheckpoint(approved: boolean) {
    if (approved && !pendingRequirements) return
    setCheckpointBusy(true)
    setError('')
    try {
      await fetchJson<{ status: string }>(`/api/runs/${activeRunId}/checkpoint`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          approved,
          requirements: approved ? pendingRequirements : null,
        }),
      })
      setPendingRequirements(null)
      setPipelineStatus(approved ? 'Requirements approved · continuing' : 'Requirements rejected')
      if (!approved) setRunning(false)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not submit requirements approval.')
    } finally {
      setCheckpointBusy(false)
    }
  }

  async function submitRun(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    if (!brief.trim() || files.length === 0) {
      setError('Add a short brief and at least one source document to start a run.')
      return
    }
    const body = new FormData()
    body.append('brief', brief)
    body.append('human_checkpoint', String(humanCheckpoint))
    if (budgetTokens.trim()) body.append('budget_tokens', budgetTokens)
    if (budgetSeconds.trim()) body.append('budget_seconds', budgetSeconds)
    files.forEach((file) => body.append('documents', file))
    setRunning(true)
    setPayload(null)
    setPendingRequirements(null)
    setActiveMode('live')
    setStageEvents({})
    setPipelineStatus('Submitting run…')
    setChatMessages([])
    setChatQuestion('')
    try {
      const created = await fetchJson<{
        id: string
        mode: 'live'
        remaining_live_runs: number
      }>('/api/runs', { method: 'POST', body })
      setActiveRunId(created.id)
      setStreamRunId(created.id)
      persistLiveRunId(created.id)
      setPipelineStatus('Queued')
      setQuota((current) =>
        current
          ? { ...current, used: current.used + 1, remaining: created.remaining_live_runs }
          : current,
      )
    } catch (reason) {
      setRunning(false)
      setPipelineStatus('Run could not start')
      setError(reason instanceof Error ? reason.message : 'Could not start the live run.')
      void loadQuota()
    }
  }

  async function submitChatQuestion(nextQuestion: string) {
    const trimmed = nextQuestion.trim()
    if (!trimmed) return
    const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    setChatQuestion('')
    setChatBusy(true)
    setChatError('')
    setChatMessages((prev) => [...prev, { id: turnId, question: trimmed, pending: true }])
    try {
      const response = await fetchJson<ChatResponse>('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: activeRunId, question: trimmed }),
      })
      setChatMessages((prev) =>
        prev.map((turn) => (turn.id === turnId ? { ...turn, response, pending: false } : turn)),
      )
      setActiveMode(response.mode)
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : 'Chat request failed.'
      setChatError(message)
      setChatMessages((prev) =>
        prev.map((turn) => (turn.id === turnId ? { ...turn, error: message, pending: false } : turn)),
      )
    } finally {
      setChatBusy(false)
    }
  }

  async function runChat(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    await submitChatQuestion(chatQuestion)
  }

  function chooseDemo(id: string) {
    setMobileNavOpen(false)
    void loadDemo(id, true)
  }

  return (
    <div className="app-shell">
      <aside id="primary-sidebar" className={`sidebar ${mobileNavOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" aria-hidden="true">
              <path d="M5 4h14v3.5H9.5v3.25H16v3.5H9.5V20H5V4Z" fill="currentColor" />
              <path d="M13.5 16.5H19V20h-5.5v-3.5Z" fill="currentColor" fillOpacity="0.45" />
            </svg>
          </div>
          <div><strong>forge<span>ai</span></strong><small>AGENT FACTORY</small></div>
          <button className="icon-button mobile-close" aria-label="Close navigation" onClick={closeMobileNav}><X size={18} /></button>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav aria-label="Main navigation">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              className={`nav-item ${page === id ? 'nav-active' : ''}`}
              key={id}
              onClick={() => { setPage(id); if (mobileNavOpen) closeMobileNav() }}
              aria-current={page === id ? 'page' : undefined}
            >
              <Icon size={17} strokeWidth={1.8} /><span>{label}</span>
              {id === 'console' && running && <span className="nav-live-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="local-card">
            <span className="local-icon"><HardDrive size={15} /></span>
            <span><b>Local-first</b><small>Your documents stay here</small></span>
            <span className="online-dot" />
          </div>
          <div className="sidebar-version">FORGEAI <span>v0.1.0</span></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <button ref={mobileMenuButton} className="icon-button mobile-menu" aria-label="Open navigation" aria-controls="primary-sidebar" aria-expanded={mobileNavOpen} onClick={() => setMobileNavOpen(true)}><Menu size={19} /></button>
          <div className="breadcrumbs"><span>Workspace</span><b>/</b><strong>{navigation.find((item) => item.id === page)?.label}</strong></div>
          <div className="topbar-right">
            <div className="mode-pill"><span className={activeMode === 'live' ? 'mode-dot live-dot' : 'mode-dot'} />{activeMode.toUpperCase()}</div>
            <div className="quota-pill" title="Daily live runs remaining"><Activity size={14} /> <span>{quota?.remaining ?? '—'} live runs left</span></div>
          </div>
        </header>

        <div className="page-wrap">
          {error && <div className="alert alert-error" role="alert"><ShieldAlert size={17} /><span>{error}</span><button aria-label="Dismiss error" onClick={() => setError('')}><X size={16} /></button></div>}
          {loadingDemo && !payload ? <LoadingState label="Loading saved run artifacts…" /> : !payload && running ? (
            <LiveProgressPage
              runId={activeRunId}
              status={pipelineStatus}
              stageEvents={stageEvents}
              pendingRequirements={pendingRequirements}
              busy={checkpointBusy}
              onApprove={() => void submitCheckpoint(true)}
              onReject={() => void submitCheckpoint(false)}
              onRequirements={setPendingRequirements}
            />
          ) : !payload ? (
            <EmptyState title="No run data loaded" message="Choose a committed demo to inspect its artifacts." action={<button className="button button-primary" onClick={() => void loadDemo('hr_policy', true)}>Load HR Policy replay</button>} />
          ) : (
            <>
              {page === 'console' && <ConsolePage
                payload={payload} demos={demos} activeRunId={activeRunId} running={running}
                pipelineStatus={pipelineStatus} stageEvents={stageEvents} quota={quota}
                brief={brief} files={files} humanCheckpoint={humanCheckpoint}
                budgetTokens={budgetTokens} budgetSeconds={budgetSeconds}
                onHumanCheckpoint={setHumanCheckpoint} onBudgetTokens={setBudgetTokens}
                onBudgetSeconds={setBudgetSeconds} onBrief={setBrief}
                onFiles={(selection) => setFiles(selection)} onSubmit={submitRun}
                onDemo={chooseDemo}
              />}
              {page === 'groundability' && <GroundabilityPage payload={payload} />}
              {page === 'scorecard' && <ScorecardPage payload={payload} chart={scoreChart} />}
              {page === 'evals' && <EvalExplorer
                cases={visibleCases} allCases={cases} selectedCase={selectedCase}
                caseResults={caseResults} result={selectedResult}
                failureCategories={[...new Set(caseResults.flatMap((item) => item.failure_category ? [item.failure_category] : []))]}
                typeFilter={caseTypeFilter}
                statusFilter={caseStatusFilter} failureFilter={failureFilter}
                onType={setCaseTypeFilter} onStatus={setCaseStatusFilter}
                onFailure={setFailureFilter} onSelect={setSelectedCaseId}
              />}
              {page === 'chat' && <ChatRunner
                payload={payload} activeRunId={activeRunId} messages={chatMessages}
                error={chatError} busy={chatBusy} question={chatQuestion}
                onQuestion={setChatQuestion} onSubmit={runChat}
                onSelectSuggestion={(value) => { void submitChatQuestion(value) }}
              />}
              {page === 'demos' && <DemoLibrary demos={demos} activeRunId={activeRunId} onSelect={chooseDemo} />}
              {page === 'defense' && <JudgeDefense payload={payload} />}
            </>
          )}
        </div>
        <footer className="footer"><span><span className="online-dot" /> API connected</span><span>Replay is deterministic · no model required</span></footer>
      </main>
      {mobileNavOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={closeMobileNav} />}
    </div>
  )
}

function PageHeading({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action?: ReactNode }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action && <div className="heading-action">{action}</div>}</div>
}

function ConsolePage({
  payload, demos, activeRunId, running, pipelineStatus, stageEvents, quota, brief,
  files, humanCheckpoint, budgetTokens, budgetSeconds, onHumanCheckpoint,
  onBudgetTokens, onBudgetSeconds, onBrief, onFiles, onSubmit, onDemo,
}: {
  payload: RunPayload
  demos: DemoSummary[]
  activeRunId: string
  running: boolean
  pipelineStatus: string
  stageEvents: Record<string, PipelineEvent>
  quota: Quota | null
  brief: string
  files: File[]
  humanCheckpoint: boolean
  budgetTokens: string
  budgetSeconds: string
  onHumanCheckpoint: (value: boolean) => void
  onBudgetTokens: (value: string) => void
  onBudgetSeconds: (value: string) => void
  onBrief: (value: string) => void
  onFiles: (files: File[]) => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
  onDemo: (id: string) => void
}) {
  const report = payload.report
  const scorecard = report.scorecard
  return <>
    <PageHeading eyebrow="AGENT FACTORY / OVERVIEW" title="Factory console" description="Build grounded, testable agents from your own source material." action={<span className="run-id"><span className="mode-dot" />{payload.mode === 'replay' ? 'REPLAY' : 'LIVE'} <code>{activeRunId.slice(0, 12)}</code></span>} />
    {payload.fallback_reason && <div className="alert alert-warning"><Info size={17} /><span>Provider unavailable: {payload.fallback_reason}. This run is showing the committed HR Policy replay.</span></div>}
    <div className="metric-grid">
      <Metric label="Final score" value={percentage(scorecard.final_score)} sub={`${scorecard.final_passed} of ${scorecard.case_count} cases passed`} icon={Gauge} tone="violet" />
      <Metric label="Supported topics" value={`${payload.groundability.assessments.filter((item) => item.verdict === 'supported').length}`} sub={`${payload.groundability.assessments.filter((item) => item.verdict === 'partial').length} partial · ${payload.groundability.unsupported_topics.length} unsupported`} icon={BookOpen} tone="blue" />
      <Metric label="Evaluation cases" value={`${scorecard.case_count}`} sub={`${Object.keys(payload.evalset.cases.reduce<Record<string, number>>((acc, item) => { acc[item.type] = (acc[item.type] ?? 0) + 1; return acc }, {})).length} case types`} icon={FlaskConical} tone="amber" />
      <Metric label="Judge canaries" value={percentage(report.judge_reliability.canary_accuracy)} sub={`${report.judge_reliability.canary_correct}/${report.judge_reliability.canary_count} identified correctly`} icon={ShieldCheck} tone="green" />
    </div>
    <div className="console-grid">
      <section className="panel create-panel">
        <PanelTitle icon={SlidersHorizontal} title="Create an agent" subtitle="Your source documents stay on this machine." />
        <form onSubmit={onSubmit}>
          <label className="field-label" htmlFor="brief">What should this agent do?</label>
          <textarea id="brief" value={brief} onChange={(event) => onBrief(event.target.value)} placeholder="Example: Answer employee questions about leave, benefits, and workplace policies. Cite the source and refuse questions outside these documents." maxLength={12000} rows={5} />
          <div className="field-meta"><span>Be specific about scope, audience, and what it should refuse.</span><span>{brief.length.toLocaleString()} / 12,000</span></div>
          <label className="field-label upload-label" htmlFor="documents">Knowledge documents</label>
          <label className="upload-box" htmlFor="documents">
            <CloudUpload size={23} />
            <strong>Drop files here or <span>browse</span></strong>
            <small>PDF, CSV, TXT or Markdown · up to 8 files · 10 MB each</small>
            <input id="documents" type="file" accept=".pdf,.csv,.txt,.md" multiple onChange={(event) => onFiles(Array.from(event.target.files ?? []))} />
          </label>
          {files.length > 0 && <div className="file-list">{files.map((file) => <div className="file-chip" key={`${file.name}-${file.size}`}><FileText size={14} /><span>{file.name}</span><small>{(file.size / (1024 * 1024)).toFixed(1)} MB</small></div>)}</div>}
          <div className="budget-fields">
            <label>Token budget<input type="number" min="1" step="1" value={budgetTokens} onChange={(event) => onBudgetTokens(event.target.value)} placeholder="No limit" /></label>
            <label>Latency budget (seconds)<input type="number" min="0.1" step="0.1" value={budgetSeconds} onChange={(event) => onBudgetSeconds(event.target.value)} placeholder="No limit" /></label>
          </div>
          <p className="inline-note">A model request already in flight may cross a budget; no further model request will start after that.</p>
          <label className="checkpoint-option"><input type="checkbox" checked={humanCheckpoint} onChange={(event) => onHumanCheckpoint(event.target.checked)} /><span><b>Pause for human approval</b><small>Review or edit the grounded requirements before agent generation.</small></span></label>
          <div className="form-footer"><span><ShieldCheck size={14} /> Max 24 MB total · 1,200 chunks</span><button className="button button-primary" type="submit" disabled={running || quota?.replay_only || quota?.remaining === 0}>{running ? <><LoaderCircle className="spin" size={16} /> Running</> : <><Play size={15} fill="currentColor" /> Run factory</>}</button></div>
          {quota?.replay_only && <p className="inline-note">This deployment is in replay-only mode. Select a demo to explore the app.</p>}
        </form>
      </section>
      <section className="panel pipeline-panel">
        <PanelTitle icon={GitBranch} title="Pipeline" subtitle={pipelineStatus} trailing={running ? <LoaderCircle className="spin muted" size={16} /> : <span className="status-ready"><span className="online-dot" />{payload.mode === 'replay' ? 'REPLAY' : 'COMPLETE'}</span>} />
        <div className="stepper">
          {stages.map(([id, label], index) => {
            const event = stageEvents[id]
            const status = event?.status ?? (payload.mode === 'replay' && !running ? 'complete' : 'pending')
            const complete = status === 'complete' || status === 'completed'
            return <div className={`step ${complete ? 'step-done' : status === 'running' ? 'step-running' : ''}`} key={id}>
              <div className="step-marker">{complete ? <Check size={13} /> : status === 'running' ? <LoaderCircle className="spin" size={13} /> : <span>{String(index + 1).padStart(2, '0')}</span>}</div>
              <div className="step-content"><div><strong>{label}</strong><span>{event?.cached ? 'cached' : complete ? 'complete' : status === 'running' ? 'in progress' : 'waiting'}</span></div>
                <small>{event ? `${formatDuration(event.duration_seconds)} · ${event.tokens ?? 0} tokens` : complete ? 'Saved stage artifact' : 'Waiting for previous stage'}</small>
              </div>
            </div>
          })}
        </div>
        <div className="pipeline-footer"><div><span className="legend-key legend-violet" />Pipeline stages</div><div><Clock3 size={13} /> {report.budget_usage.uncached_tokens.toLocaleString()} uncached tokens</div></div>
      </section>
    </div>
    <div className="section-row"><div><h2>Recent demos</h2><p>Committed runs work without a configured model provider.</p></div><button className="text-button" onClick={() => onDemo(demos[0]?.id ?? 'hr_policy')}>Browse library <ArrowUpRight size={14} /></button></div>
    <div className="demo-strip">{demos.map((demo) => <DemoCard demo={demo} key={demo.id} selected={activeRunId === demo.id} onClick={() => onDemo(demo.id)} compact />)}</div>
  </>
}

function LiveProgressPage({
  runId,
  status,
  stageEvents,
  pendingRequirements,
  busy,
  onApprove,
  onReject,
  onRequirements,
}: {
  runId: string
  status: string
  stageEvents: Record<string, PipelineEvent>
  pendingRequirements: RequirementsData | null
  busy: boolean
  onApprove: () => void
  onReject: () => void
  onRequirements: (requirements: RequirementsData) => void
}) {
  return <>
    <PageHeading eyebrow="AGENT FACTORY / LIVE RUN" title="Factory is running" description="Stages stream from the pipeline as work completes. Results appear when the report is ready." action={<span className="run-id"><span className="mode-dot live-dot" />LIVE <code>{runId.slice(0, 12)}</code></span>} />
    <section className="panel pipeline-panel live-progress-panel">
      <PanelTitle icon={GitBranch} title="Pipeline progress" subtitle={status} trailing={<LoaderCircle className="spin muted" size={16} />} />
      <div className="stepper">
        {stages.map(([id, label], index) => {
          const event = stageEvents[id]
          const stageStatus = event?.status ?? 'pending'
          const complete = stageStatus === 'complete' || stageStatus === 'completed'
          return <div className={`step ${complete ? 'step-done' : stageStatus === 'running' ? 'step-running' : ''}`} key={id}>
            <div className="step-marker">{complete ? <Check size={13} /> : stageStatus === 'running' ? <LoaderCircle className="spin" size={13} /> : <span>{String(index + 1).padStart(2, '0')}</span>}</div>
            <div className="step-content"><div><strong>{label}</strong><span>{event?.cached ? 'cached' : complete ? 'complete' : stageStatus === 'running' ? 'in progress' : 'waiting'}</span></div><small>{event ? `${formatDuration(event.duration_seconds)} · ${event.tokens ?? 0} tokens` : 'Waiting for previous stage'}</small></div>
          </div>
        })}
      </div>
      <div className="pipeline-footer"><div><span className="legend-key legend-violet" />Pipeline stages</div><div>Live event stream · reconnectable</div></div>
    </section>
    {pendingRequirements && <section className="panel checkpoint-panel">
      <PanelTitle icon={BadgeCheck} title="Review requirements" subtitle="The pipeline is paused before agent generation. Edit the intake result, then explicitly approve or reject it." />
      <div className="checkpoint-form">
        <label>Scope<input value={pendingRequirements.scope} onChange={(event) => onRequirements({ ...pendingRequirements, scope: event.target.value })} /></label>
        <label>Audience<input value={pendingRequirements.audience} onChange={(event) => onRequirements({ ...pendingRequirements, audience: event.target.value })} /></label>
        <label>Tone<input value={pendingRequirements.tone} onChange={(event) => onRequirements({ ...pendingRequirements, tone: event.target.value })} /></label>
        <label>Must answer topics<textarea rows={4} value={pendingRequirements.must_answer.join('\n')} onChange={(event) => onRequirements({ ...pendingRequirements, must_answer: event.target.value.split('\n').map((item) => item.trim()).filter(Boolean) })} /></label>
        <label>Must refuse topics<textarea rows={3} value={pendingRequirements.must_refuse.join('\n')} onChange={(event) => onRequirements({ ...pendingRequirements, must_refuse: event.target.value.split('\n').map((item) => item.trim()).filter(Boolean) })} /></label>
        <div className="checkpoint-evidence clarification-editor">
          <strong>Intake clarifications</strong>
          {pendingRequirements.clarifications.map((item, index) => <div className="clarification-edit-row" key={`clarification-${index}`}>
            <label>Question<input value={item.q} onChange={(event) => onRequirements({ ...pendingRequirements, clarifications: pendingRequirements.clarifications.map((current, position) => position === index ? { ...current, q: event.target.value } : current) })} /></label>
            <label>Answer<input value={item.a} onChange={(event) => onRequirements({ ...pendingRequirements, clarifications: pendingRequirements.clarifications.map((current, position) => position === index ? { ...current, a: event.target.value } : current) })} /></label>
            <button className="icon-button" type="button" aria-label={`Remove clarification ${index + 1}`} onClick={() => onRequirements({ ...pendingRequirements, clarifications: pendingRequirements.clarifications.filter((_current, position) => position !== index) })}><X size={14} /></button>
          </div>)}
          <button className="text-button" type="button" disabled={pendingRequirements.clarifications.length >= 5} onClick={() => onRequirements({ ...pendingRequirements, clarifications: [...pendingRequirements.clarifications, { q: '', a: '' }] })}>Add clarification</button>
        </div>
        <div className="checkpoint-evidence"><strong>Groundability checks</strong><div>{pendingRequirements.groundability.map((item) => <span className={`badge badge-${item.verdict}`} key={item.topic}>{item.verdict} · {item.topic}</span>)}</div><small>If answerable topics change, the backend re-runs groundability before generation.</small></div>
        <div className="checkpoint-actions"><button className="button button-secondary" disabled={busy} onClick={onReject} type="button">Reject and stop</button><button className="button button-primary" disabled={busy} onClick={onApprove} type="button">{busy ? <LoaderCircle className="spin" size={15} /> : <Check size={15} />} Approve requirements</button></div>
      </div>
    </section>}
  </>
}

function GroundabilityPage({ payload }: { payload: RunPayload }) {
  const { requirements } = payload.report
  const evidence = payload.evaluation.case_results.flatMap((item) => item.retrieved_chunks)
  const allTopics = payload.groundability.assessments
  return <>
    <PageHeading eyebrow="INTAKE / REQUIREMENTS" title="Requirements & groundability" description="See what the source material can support before an agent answers." action={<span className="small-tag"><FileText size={14} />{payload.digest.documents.length} source documents</span>} />
    <div className="ground-grid">
      <section className="panel brief-panel"><PanelTitle icon={FileText} title="Interpreted scope" subtitle="Extracted from the intake brief and source documents" />
        <div className="scope-row"><span>Agent scope</span><p>{requirements.scope}</p></div>
        <div className="scope-row"><span>Audience</span><p>{requirements.audience}</p></div>
        <div className="scope-row"><span>Tone</span><p>{requirements.tone}</p></div>
        <div className="two-lists"><div><h3><CheckCircle2 size={15} /> Must answer</h3>{requirements.must_answer.map((item) => <div className="requirement-item" key={item}>{item}</div>)}</div><div><h3><ShieldAlert size={15} /> Must refuse</h3>{requirements.must_refuse.map((item) => <div className="requirement-item" key={item}>{item}</div>)}</div></div>
        {requirements.warnings.length > 0 && <div className="warning-list">{requirements.warnings.map((warning) => <p key={warning}><Info size={14} />{warning}</p>)}</div>}
      </section>
      <section className="panel source-panel"><PanelTitle icon={Database} title="Source inventory" subtitle="Documents available to retrieval" />
        {payload.digest.documents.map((document) => <div className="source-doc" key={document.filename}><span className="doc-icon"><FileText size={17} /></span><div><strong>{document.filename}</strong><small>{document.type} · {document.page_or_row_count} pages / rows</small>{document.headings.length > 0 && <div className="doc-headings">{document.headings.slice(0, 4).join(' · ')}</div>}</div><BadgeCheck size={17} className="green-icon" /></div>)}
      </section>
    </div>
    <div className="section-row"><div><h2>Topic support map</h2><p>Every requirement is checked against retrieved evidence and similarity coverage.</p></div><span className="support-summary">{allTopics.filter((topic) => topic.verdict === 'supported').length} supported <i /> {allTopics.filter((topic) => topic.verdict === 'partial').length} partial <i /> {allTopics.filter((topic) => topic.verdict === 'unsupported').length} unsupported</span></div>
    <section className="panel topic-panel">
      {allTopics.map((topic) => {
        const chunks = evidence.filter((chunk) => topic.evidence_chunk_ids.includes(chunk.id))
        return <article className="topic-item" key={topic.topic}>
          <div className="topic-header"><span className={`verdict-dot verdict-${topic.verdict}`} /><strong>{topic.topic}</strong><span className={`badge badge-${topic.verdict}`}>{topic.verdict}</span><span className="topic-score">{percentage(topic.similarity_coverage)} coverage</span></div>
          <p>{topic.note || 'No additional notes were recorded for this topic.'}</p>
          {topic.evidence_chunk_ids.length > 0 ? <div className="evidence-stack">{topic.evidence_chunk_ids.map((id) => {
            const chunk = chunks.find((item) => item.id === id)
            return <div className="evidence-chip" key={id}><code>{id}</code><span>{chunk?.doc ?? 'Evidence reference saved in groundability report'}{chunk ? ` — ${chunk.text.slice(0, 180)}${chunk.text.length > 180 ? '…' : ''}` : ''}</span></div>
          })}</div> : <div className="no-evidence"><CircleHelp size={14} />No evidence chunks linked to this topic.</div>}
        </article>
      })}
      {allTopics.length === 0 && <EmptyState title="No topic assessments" message="This report did not include groundability assessments." />}
    </section>
  </>
}

function ScorecardPage({ payload, chart }: { payload: RunPayload; chart: { iteration: number; score: number }[] }) {
  const scorecard = payload.report.scorecard
  const byType = new Map<string, { cases: number; passed: number; score: number }>()
  for (const item of payload.evalset.cases) {
    const result = payload.evaluation.case_results.find((candidate) => candidate.case_id === item.id)
    const aggregate = byType.get(item.type) ?? { cases: 0, passed: 0, score: 0 }
    aggregate.cases += 1
    aggregate.passed += result?.final.passed ? 1 : 0
    aggregate.score += result?.final.score ?? 0
    byType.set(item.type, aggregate)
  }
  const types = [...byType].map(([value, aggregate]) => ({
    value,
    case_count: aggregate.cases,
    passed_count: aggregate.passed,
    mean_score: aggregate.cases ? aggregate.score / aggregate.cases : 0,
  }))
  return <>
    <PageHeading eyebrow="EVALUATION / OPTIMIZATION" title="Scorecard" description="Track measured quality across optimizer iterations. Rejected patches remain visible." />
    <div className="metric-grid score-metrics">
      <Metric label="Initial score" value={percentage(scorecard.initial_score)} sub={`${scorecard.initial_passed} passing before optimization`} icon={ArrowDownRight} tone="amber" />
      <Metric label="Final score" value={percentage(scorecard.final_score)} sub={`${scorecard.final_passed} passing after optimization`} icon={scorecard.final_score >= scorecard.initial_score ? ArrowUpRight : ArrowDownRight} tone="violet" />
      <Metric label="Net change" value={`${scorecard.final_score - scorecard.initial_score >= 0 ? '+' : ''}${((scorecard.final_score - scorecard.initial_score) * 100).toFixed(1)} pts`} sub={`${scorecard.iterations.length} optimizer iterations`} icon={Activity} tone="blue" />
      <Metric label="Uncached tokens" value={payload.report.budget_usage.uncached_tokens.toLocaleString()} sub={payload.report.budget_usage.over_limit ? 'Requested limit exceeded' : 'Within requested limit'} icon={Coins} tone="green" />
    </div>
    <section className="panel chart-panel"><PanelTitle icon={Activity} title="Overall score by iteration" subtitle="Final retained score after each patch attempt" />
      <Suspense fallback={<div className="loading-state"><LoaderCircle className="spin" size={18} />Loading score chart…</div>}><ScoreChart data={chart} /></Suspense>
      <div className="chart-legend"><span><i className="legend-line" />Overall score</span><span>Each optimizer patch is evaluated against the same case set.</span></div>
    </section>
    <section className="panel breakdown-panel"><PanelTitle icon={FlaskConical} title="Final score by case type" subtitle="Per-category view after the last recorded optimizer iteration" />
      {types.length > 0 ? <div className="breakdown-grid">{types.map((item) => <div className="breakdown-item" key={item.value}><div className="breakdown-heading"><strong>{item.value.replaceAll('_', ' ')}</strong><span>{item.passed_count}/{item.case_count} passed</span></div><div className="progress-track"><div style={{ width: percentage(item.mean_score) }} /></div><div className="breakdown-foot"><span>Mean score</span><b>{percentage(item.mean_score)}</b></div></div>)}</div> : <EmptyState title="No iteration breakdown" message="This run has no optimizer iteration snapshots." />}
    </section>
    <div className="section-row"><div><h2>Patch timeline</h2><p>Review every attempted diff, its target failures, and measured outcome.</p></div><span className="small-tag"><GitBranch size={14} />{scorecard.iterations.length} patches</span></div>
    <div className="timeline">{scorecard.iterations.map((iteration) => <article className="panel patch-card" key={iteration.iteration}>
      <div className="patch-top"><div className="patch-index">0{iteration.iteration}</div><div className="patch-title"><h3>{iteration.patch.type.replaceAll('_', ' ')}</h3><p>{iteration.patch.rationale || 'No patch rationale was recorded.'}</p></div><span className={`badge ${iteration.kept ? 'badge-supported' : 'badge-unsupported'}`}>{iteration.kept ? 'KEPT' : 'REJECTED'}</span></div>
      <div className="patch-stats"><span>Score <b>{percentage(iteration.score_before)} <ArrowUpRight size={12} /> {percentage(iteration.score_after)}</b></span><span>Cases passed <b>{iteration.passed_before} → {iteration.passed_after}</b></span><span>Latency <b>{formatDuration(iteration.latency_seconds)}</b></span><span>Tokens <b>{iteration.token_usage.toLocaleString()}</b></span></div>
      {iteration.failures_addressed.length > 0 && <div className="targeted-failures"><span>Targeted cases</span>{iteration.failures_addressed.map((id) => <code key={id}>{id}</code>)}</div>}
      <details className="diff-details"><summary><TerminalSquare size={14} /> View patch diff <ChevronDown size={14} /></summary><pre>{iteration.patch.diff || 'No unified diff was recorded.'}</pre></details>
    </article>)}</div>
    <div className="note-banner"><Info size={16} /><span>Scores reflect observed evaluation results; no target score or 100% pass rate is assumed.</span></div>
  </>
}

function EvalExplorer({
  cases, allCases, caseResults, failureCategories, selectedCase, result, typeFilter, statusFilter, failureFilter,
  onType, onStatus, onFailure, onSelect,
}: {
  cases: EvalCase[]
  allCases: EvalCase[]
  caseResults: CaseResult[]
  failureCategories: string[]
  selectedCase?: EvalCase
  result?: CaseResult
  typeFilter: string
  statusFilter: string
  failureFilter: string
  onType: (value: string) => void
  onStatus: (value: string) => void
  onFailure: (value: string) => void
  onSelect: (id: string) => void
}) {
  return <>
    <PageHeading eyebrow="EVALUATION / CASES" title="Eval explorer" description="Inspect generated questions, expected facts, retrieval, and layered judge decisions." action={<span className="small-tag"><FlaskConical size={14} />{allCases.length} cases</span>} />
    <div className="filter-bar">
      <label>Type<select value={typeFilter} onChange={(event) => onType(event.target.value)}><option value="all">All types</option>{[...new Set(allCases.map((item) => item.type))].map((type) => <option key={type}>{type}</option>)}</select></label>
      <label>Outcome<select value={statusFilter} onChange={(event) => onStatus(event.target.value)}><option value="all">All outcomes</option><option value="passed">Passed</option><option value="failed">Failed</option></select></label>
      <label>Failure category<select value={failureFilter} onChange={(event) => onFailure(event.target.value)}><option value="all">All categories</option>{failureCategories.map((category) => <option key={category}>{category}</option>)}</select></label>
      <span className="filter-count">{cases.length} shown</span>
    </div>
    <div className="eval-layout">
      <section className="panel case-table-panel"><div className="table-scroll"><table><thead><tr><th>CASE</th><th>TYPE</th><th>RESULT</th><th>SCORE</th></tr></thead><tbody>{cases.map((item) => {
        const caseResult = caseResults.find((candidate) => candidate.case_id === item.id)
        return <tr className={selectedCase?.id === item.id ? 'selected-row' : ''} key={item.id} onClick={() => onSelect(item.id)} tabIndex={0} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') onSelect(item.id) }}><td><strong>{item.id}</strong><span>{item.question}</span></td><td><span className="type-pill">{item.type.replaceAll('_', ' ')}</span></td><td>{caseResult ? <span className={`result-state ${caseResult.final.passed ? 'result-pass' : 'result-fail'}`}>{caseResult.final.passed ? <CheckCircle2 size={14} /> : <XCircle size={14} />}{caseResult.final.passed ? 'Pass' : 'Fail'}</span> : <span className="muted">—</span>}</td><td>{caseResult ? percentage(caseResult.final.score) : '—'}</td></tr>
      })}</tbody></table>{cases.length === 0 && <EmptyState title="No matching cases" message="Change or clear the current filters." />}</div></section>
      <section className="panel case-detail">
        {selectedCase ? <>
          <div className="detail-eyebrow"><span className="type-pill">{selectedCase.type.replaceAll('_', ' ')}</span><code>{selectedCase.id}</code>{selectedCase.should_refuse && <span className="badge badge-partial">Expected refusal</span>}</div>
          <h2>{selectedCase.question}</h2>
          <div className="detail-block"><h3>Expected facts</h3>{selectedCase.expected_facts.length ? <ul>{selectedCase.expected_facts.map((fact) => <li key={fact}>{fact}</li>)}</ul> : <p>No expected facts recorded.</p>}</div>
          <div className="detail-block"><h3>Expected sources</h3><div className="tag-row">{selectedCase.expected_sources.map((source) => <code key={source}>{source}</code>)}</div></div>
          <div className="detail-block"><h3>Agent response</h3><div className="answer-box">{result?.agent_answer || result?.agent_error || 'No saved answer for this case.'}</div></div>
          <div className="detail-block"><h3>Retrieved evidence <span className="heading-count">{result?.retrieved_chunks.length ?? 0}</span></h3>{result?.retrieved_chunks.length ? result.retrieved_chunks.map((chunk) => <div className="retrieved-card" key={chunk.id}><div><code>{chunk.id}</code><span>{chunk.doc}</span></div><p>{chunk.text}</p></div>) : <p>No retrieved chunks recorded.</p>}</div>
          <div className="decision-grid"><div><h3>Deterministic checks</h3><Decision label="Fact recall" value={percentage(result?.deterministic.fact_recall)} ok={Boolean(result?.deterministic.fact_recall === 1)} /><Decision label="Correct source" value={result?.deterministic.cited_correct_source ? 'Correct' : 'Not correct'} ok={Boolean(result?.deterministic.cited_correct_source)} /><Decision label="Refusal" value={result?.deterministic.refusal_correct ? 'Correct' : 'Not correct'} ok={Boolean(result?.deterministic.refusal_correct)} /></div><div><h3>LLM judge rationale</h3><p>{result?.llm_judge?.rationale ?? 'No LLM judgment was recorded for this case.'}</p>{result?.failure_category && <span className="badge badge-unsupported">{result.failure_category.replaceAll('_', ' ')}</span>}</div></div>
        </> : <EmptyState title="Select a case" message="Choose a row to inspect its evidence and evaluation." />}
      </section>
    </div>
  </>
}

function ChatRunner({
  payload, activeRunId, messages, error, busy, question, onQuestion, onSubmit, onSelectSuggestion,
}: {
  payload: RunPayload
  activeRunId: string
  messages: ChatTurn[]
  error: string
  busy: boolean
  question: string
  onQuestion: (value: string) => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
  onSelectSuggestion: (value: string) => void
}) {
  const examples = payload.evalset.cases.slice(0, 8)
  const contentRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = contentRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }, [messages])

  return <>
    <PageHeading eyebrow="RUNTIME / INTERACTIVE" title="Chat runner" description="Try the generated agent or replay a saved evaluation answer. Replay works offline." action={<span className="run-id"><span className="mode-dot" />{payload.mode.toUpperCase()} <code>{activeRunId.slice(0, 12)}</code></span>} />
    <div className="chat-layout">
      <section className="panel chat-panel"><div className="chat-head"><span className="agent-avatar"><Bot size={19} /></span><div><strong>{payload.definition.name}</strong><small>{payload.mode === 'replay' ? 'Saved evaluation replay' : 'Live agent'} · {payload.definition.tools.length} tools configured</small></div><span className={`badge ${payload.mode === 'replay' ? 'badge-blue' : 'badge-supported'}`}>{payload.mode.toUpperCase()}</span></div>
        <div className="chat-content" ref={contentRef}>
          {messages.length === 0 ? <div className="chat-empty"><span className="chat-empty-icon"><MessageSquareText size={23} /></span><h2>Ask a grounded question</h2><p>Choose an evaluation question for a saved replay, or type your own for a live run.</p></div> : <div className="chat-thread">
            {messages.map((turn) => (
              <div className="chat-turn" key={turn.id}>
                <div className="user-bubble">{turn.response?.question || turn.question}</div>
                {turn.pending && <div className="chat-pending"><LoaderCircle className="spin" size={15} /><span>Generating grounded answer…</span></div>}
                {turn.error && <div className="alert alert-error" role="alert"><Info size={15} />{turn.error}</div>}
                {turn.response && <>
                  <div className="assistant-message">
                    <div className="answer-box">{turn.response.answer.answer}</div>
                    {turn.response.answer.refused && <div className="inline-note"><ShieldAlert size={14} />Agent refused this question{turn.response.answer.refusal_reason ? `: ${turn.response.answer.refusal_reason}` : '.'}</div>}
                    {turn.response.fallback_reason && <div className="alert alert-warning"><Info size={15} />Provider error; displayed the saved replay answer instead.</div>}
                  </div>
                  <div className="chat-inspector">
                    <details>
                      <summary>
                        <Database size={14} /> Sources &amp; retrieved chunks
                        <span>
                          {turn.response.answer.sources.length} {turn.response.answer.sources.length === 1 ? 'source' : 'sources'} · {turn.response.retrieved_chunks.length} {turn.response.retrieved_chunks.length === 1 ? 'chunk' : 'chunks'}
                        </span>
                        <ChevronDown size={14} />
                      </summary>
                      {turn.response.answer.sources.length > 0 && (
                        <div className="source-tags">
                          <span>Sources</span>
                          {turn.response.answer.sources.map((source) => <code key={source.chunk_id}>{source.doc} · {source.chunk_id}</code>)}
                        </div>
                      )}
                      {turn.response.retrieved_chunks.map((chunk) => <div className="retrieved-card" key={chunk.id}><div><code>{chunk.id}</code><span>{chunk.doc}</span></div><p>{chunk.text}</p></div>)}
                      {turn.response.answer.sources.length === 0 && turn.response.retrieved_chunks.length === 0 && <p className="muted">No sources or retrieved chunk details were saved.</p>}
                    </details>
                    <details><summary><TerminalSquare size={14} /> Tool calls <span>{turn.response.tool_calls.length}{turn.response.tool_calls_captured === false ? ' · not captured in replay' : ''}</span><ChevronDown size={14} /></summary>{turn.response.tool_calls.length ? <pre>{JSON.stringify(turn.response.tool_calls, null, 2)}</pre> : <p className="muted">No tool calls were recorded for this response.</p>}</details>
                    {turn.response.evaluation && <details><summary><ShieldCheck size={14} /> Saved evaluation <span>{turn.response.evaluation.final.passed ? 'Pass' : 'Fail'}</span><ChevronDown size={14} /></summary><p>{turn.response.evaluation.llm_judge?.rationale ?? 'No LLM judge rationale was recorded.'}</p></details>}
                  </div>
                </>}
              </div>
            ))}
          </div>}
        </div>
        <form className="chat-composer" onSubmit={onSubmit}><label className="sr-only" htmlFor="chat-question">Question</label><textarea id="chat-question" value={question} onChange={(event) => onQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); if (!busy && question.trim()) event.currentTarget.form?.requestSubmit() } }} placeholder="Ask a question about the agent's knowledge… (Enter to send, Shift+Enter for new line)" rows={2} maxLength={2000} /><button className="button button-primary" type="submit" disabled={busy || !question.trim()}>{busy ? <LoaderCircle className="spin" size={16} /> : <Play size={15} fill="currentColor" />} Send</button></form>
        {error && <div className="chat-error" role="alert"><Info size={14} />{error}</div>}
      </section>
      <aside className="panel suggestions-panel"><PanelTitle icon={FlaskConical} title="Try an eval question" subtitle="Replay answers are saved from evaluation runs." />{examples.map((item) => <button type="button" className="suggestion" key={item.id} disabled={busy} onClick={() => onSelectSuggestion(item.question)}><span className="type-pill">{item.type.replaceAll('_', ' ')}</span><span>{item.question}</span><ArrowUpRight size={14} /></button>)}<div className="replay-notice"><Info size={15} /><span>Replay matches exact saved questions. Live chat calls the configured model provider.</span></div></aside>
    </div>
  </>
}

function DemoLibrary({ demos, activeRunId, onSelect }: { demos: DemoSummary[]; activeRunId: string; onSelect: (id: string) => void }) {
  return <>
    <PageHeading eyebrow="ARTIFACTS / EXAMPLES" title="Demo library" description="Load committed runs instantly. Replay mode works with the LLM provider turned off." action={<span className="small-tag"><Database size={14} />{demos.length} saved runs</span>} />
    <div className="replay-banner"><span className="replay-icon"><RefreshCw size={17} /></span><div><strong>Replays are deterministic and offline</strong><p>Each demo includes the real scorecard, evaluation cases, judge results, and optimizer artifacts from its committed run.</p></div><span className="badge badge-blue">NO MODEL NEEDED</span></div>
    <div className="demo-grid">{demos.map((demo) => <DemoCard demo={demo} key={demo.id} selected={activeRunId === demo.id} onClick={() => onSelect(demo.id)} />)}</div>
  </>
}

function JudgeDefense({ payload }: { payload: RunPayload }) {
  const reliability = payload.report.judge_reliability
  return <>
    <PageHeading eyebrow="RELIABILITY / SELF-CRITIQUE" title="How the factory distrusts itself" description="Judges can be wrong too. These measurements show the safeguards applied to this run." />
    <div className="metric-grid">
      <Metric label="Canary accuracy" value={percentage(reliability.canary_accuracy)} sub={`${reliability.canary_correct}/${reliability.canary_count} raw judge decisions correct`} icon={ShieldCheck} tone="green" />
      <Metric label="Combined accuracy" value={percentage(reliability.combined_canary_accuracy)} sub={`${reliability.combined_canary_correct}/${reliability.canary_count} after deterministic checks`} icon={BadgeCheck} tone="violet" />
      <Metric label="Judge disagreement" value={percentage(reliability.disagreement_rate)} sub={`${reliability.disagreement_count}/${reliability.compared_case_count} compared cases`} icon={Activity} tone="amber" />
      <Metric label="Planted checks" value={`${payload.evaluation.canaries.length}`} sub="Known-good and known-bad answers" icon={FlaskConical} tone="blue" />
    </div>
    <section className="panel defense-explainer"><PanelTitle icon={ShieldAlert} title="Defense in depth" subtitle="A model verdict never overrides a failed deterministic contract." />
      <div className="defense-steps"><div><span>01</span><div><strong>Deterministic checks first</strong><p>Expected fact recall, source citation, and refusal correctness are computed independently for every case.</p></div></div><div><span>02</span><div><strong>Independent LLM judge</strong><p>The judge assesses grounding, correctness, and whether the answer addresses the question. It is configured separately from the agent model.</p></div></div><div><span>03</span><div><strong>Canaries expose judge weaknesses</strong><p>Known-good answers, planted hallucinations, contradictions, and refusal traps measure whether the judge catches failure modes.</p></div></div><div><span>04</span><div><strong>Conservative final decision</strong><p>Final pass requires deterministic success and the LLM judge to pass. Disagreements are recorded rather than hidden.</p></div></div></div>
    </section>
    <div className="section-row"><div><h2>Canary results</h2><p>Planted answers have known expected outcomes; this is the measured judge behavior.</p></div><span className="small-tag">{payload.evaluation.canaries.length} test cases</span></div>
    <section className="panel canary-table"><div className="table-scroll"><table><thead><tr><th>CANARY</th><th>EXPECTED</th><th>DETERMINISTIC</th><th>LLM JUDGE</th><th>COMBINED</th></tr></thead><tbody>{payload.evaluation.canaries.map((canary) => <tr key={canary.name}><td><strong>{canary.name.replaceAll('_', ' ')}</strong></td><td><PassFail value={canary.expected_pass} /></td><td><PassFail value={canary.deterministic_pass} /></td><td><PassFail value={canary.llm_judge_pass} /></td><td><PassFail value={canary.final_pass} /></td></tr>)}</tbody></table></div></section>
    {payload.report.known_limitations.length > 0 && <section className="panel limitation-panel"><PanelTitle icon={Info} title="Known limitations" subtitle="Reported limitations from the run artifact" />{payload.report.known_limitations.map((item) => <p key={item}>{item}</p>)}</section>}
  </>
}

function DemoCard({ demo, selected, onClick, compact = false }: { demo: DemoSummary; selected: boolean; onClick: () => void; compact?: boolean }) {
  return <button className={`demo-card ${selected ? 'demo-selected' : ''} ${compact ? 'demo-compact' : ''}`} onClick={onClick}>
    <div className="demo-card-top"><span className="demo-icon"><Database size={18} /></span><span className="badge badge-blue">REPLAY</span></div>
    <h3>{demo.name}</h3><p>{demo.case_count} evaluation cases · {demo.remaining_failures} remaining failures</p>
    <div className="demo-score-row"><span><strong>{percentage(demo.score)}</strong><small>final score</small></span><span><strong>{demo.passed}/{demo.case_count}</strong><small>passed</small></span><span><strong>{percentage(demo.canary_accuracy)}</strong><small>canary accuracy</small></span></div>
    {!compact && <div className="demo-categories">{Object.entries(demo.case_counts).map(([type, count]) => <span key={type}>{type.replaceAll('_', ' ')} <b>{count}</b></span>)}</div>}
    <div className="demo-card-action">{selected ? <><CheckCircle2 size={15} /> Currently loaded</> : <>Load this demo <ArrowUpRight size={15} /></>}</div>
  </button>
}

function Metric({ label, value, sub, icon: Icon, tone }: { label: string; value: string; sub: string; icon: LucideIcon; tone: string }) {
  return <div className="metric-card"><span className={`metric-icon metric-${tone}`}><Icon size={17} /></span><div className="metric-main"><span>{label}</span><strong>{value}</strong><small>{sub}</small></div></div>
}

function PanelTitle({ icon: Icon, title, subtitle, trailing }: { icon: LucideIcon; title: string; subtitle: string; trailing?: ReactNode }) {
  return <div className="panel-title"><span className="panel-title-icon"><Icon size={16} /></span><div><h2>{title}</h2><p>{subtitle}</p></div>{trailing && <div className="panel-trailing">{trailing}</div>}</div>
}

function Decision({ label, value, ok }: { label: string; value: string; ok: boolean }) {
  return <div className="decision-row"><span>{label}</span><strong className={ok ? 'decision-ok' : 'decision-no'}>{ok ? <CheckCircle2 size={14} /> : <XCircle size={14} />}{value}</strong></div>
}

function PassFail({ value }: { value: boolean }) {
  return <span className={`result-state ${value ? 'result-pass' : 'result-fail'}`}>{value ? <CheckCircle2 size={14} /> : <XCircle size={14} />}{value ? 'Pass' : 'Fail'}</span>
}

function LoadingState({ label }: { label: string }) {
  return <div className="loading-state"><LoaderCircle className="spin" size={22} /><span>{label}</span></div>
}

function EmptyState({ title, message, action }: { title: string; message: string; action?: ReactNode }) {
  return <div className="empty-state"><span><CircleHelp size={20} /></span><strong>{title}</strong><p>{message}</p>{action}</div>
}

export default App
