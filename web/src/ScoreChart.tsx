import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

type Props = { data: { iteration: number; score: number }[] }

function percentage(value: number): string {
  return `${Math.round(value * 100)}%`
}

export default function ScoreChart({ data }: Props) {
  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 20, left: 4, bottom: 12 }}>
          <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="4 4" vertical={false} />
          <XAxis
            dataKey="iteration"
            tickFormatter={(value: number) => (value === 0 ? 'Initial' : `Iter ${value}`)}
            tickLine={false}
            axisLine={false}
            dy={8}
            padding={{ left: 16, right: 16 }}
            tick={{
              fill: 'var(--text-muted)',
              fontSize: 12,
              fontFamily: 'var(--font-mono)',
            }}
          />
          <YAxis
            width={48}
            domain={[0, 1]}
            ticks={[0, 0.25, 0.5, 0.75, 1]}
            tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
            tickLine={false}
            axisLine={false}
            tick={{
              fill: 'var(--text-muted)',
              fontSize: 12,
              fontFamily: 'var(--font-mono)',
            }}
          />
          <Tooltip
            formatter={(value) => [percentage(Number(value)), 'Score']}
            labelFormatter={(value) => (Number(value) === 0 ? 'Initial' : `Iteration ${value}`)}
            contentStyle={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-strong)',
              borderRadius: 'var(--radius-sm)',
              color: 'var(--text-primary)',
              fontSize: 'var(--text-xs)',
              fontFamily: 'var(--font-sans)',
              boxShadow: 'var(--shadow-sm)',
            }}
            itemStyle={{
              color: 'var(--accent-text)',
              fontFamily: 'var(--font-mono)',
            }}
          />
          <Line
            type="monotone"
            dataKey="score"
            stroke="var(--accent-solid)"
            strokeWidth={2.5}
            dot={{
              r: 4,
              fill: 'var(--bg-surface)',
              stroke: 'var(--accent-solid)',
              strokeWidth: 2.5,
            }}
            activeDot={{
              r: 6,
              fill: 'var(--accent-solid)',
              stroke: 'var(--bg-surface)',
              strokeWidth: 2,
            }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
