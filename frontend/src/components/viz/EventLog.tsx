import { useStore } from '../../store/useStore';

const LEVEL_COLORS: Record<string, string> = {
  info: 'var(--text-faint)',
  success: 'var(--accent-green)',
  warn: 'var(--accent-yellow)',
  error: 'var(--accent-red)',
};
const LEVEL_PREFIX: Record<string, string> = {
  info: '·',
  success: '✓',
  warn: '⚠',
  error: '✗',
};

function fmt(ts: number) {
  const d = new Date(ts);
  return `${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')}`;
}

export default function EventLog() {
  const events = useStore((s) => s.events);

  return (
    <div className="panel" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="panel-header">
        <span className="dot" style={{ background: 'var(--accent-purple)', boxShadow: '0 0 6px var(--accent-purple)' }} />
        Event Log
        <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', marginLeft: 'auto' }}>
          {events.length} events
        </span>
      </div>
      <div style={{ flex: 1, overflow: 'auto', padding: '4px 0' }}>
        {events.map((e) => (
          <div key={e.id} style={{
            display: 'flex',
            gap: 8,
            padding: '3px 10px',
            borderBottom: '1px solid rgba(99,140,180,0.04)',
            fontFamily: 'JetBrains Mono',
            fontSize: 10,
            lineHeight: 1.5,
          }}>
            <span style={{ color: 'var(--text-faint)', flexShrink: 0 }}>{fmt(e.ts)}</span>
            <span style={{ color: LEVEL_COLORS[e.level], flexShrink: 0 }}>{LEVEL_PREFIX[e.level]}</span>
            <span style={{ color: e.level === 'info' ? 'var(--text-muted)' : LEVEL_COLORS[e.level] }}>{e.text}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
