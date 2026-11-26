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
    <>
      <div className="chart-container">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 12, left: -18, bottom: 0 }}>
            <CartesianGrid stroke="#e8eaf0" strokeDasharray="4 5" vertical={false} />
            <XAxis
              dataKey="iteration"
              tickFormatter={(value: number) => value === 0 ? 'Initial' : `Iter ${value}`}
              tickLine={false}
              axisLine={false}
            />
            <YAxis
              domain={[0, 1]}
              tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
              tickLine={false}
              axisLine={false}
            />
            <Tooltip
              formatter={(value) => [percentage(Number(value)), 'Score']}
              labelFormatter={(value) => Number(value) === 0 ? 'Initial' : `Iteration ${value}`}
            />
            <Line
              type="monotone"
              dataKey="score"
              stroke="#6855d9"
              strokeWidth={3}
              dot={{ r: 5, fill: '#fff', strokeWidth: 3 }}
              activeDot={{ r: 7 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  )
}
