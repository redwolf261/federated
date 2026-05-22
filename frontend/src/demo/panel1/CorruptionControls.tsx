import { useDemoStore } from '../store/useDemoStore';
import { T } from '../theme';

const CORRUPTIONS = [
  { id: 'none',        label: 'Clean',     icon: '✓' },
  { id: 'noise',       label: 'Noise',     icon: '≋' },
  { id: 'blur',        label: 'Blur',      icon: '◌' },
  { id: 'brightness',  label: 'Brightness', icon: '☀' },
  { id: 'compression', label: 'JPEG',      icon: '⊞' },
  { id: 'contrast',    label: 'Contrast',  icon: '◑' },
  { id: 'pixelate',    label: 'Pixelate',  icon: '⊡' },
] as const;

type CorruptionId = (typeof CORRUPTIONS)[number]['id'];

export default function CorruptionControls() {
  const { corruptionType, corruptionSeverity, setCorruption } = useDemoStore();

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textMuted, letterSpacing: '0.1em' }}>
        CORRUPTION TOGGLE
      </div>
      <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
        {CORRUPTIONS.map(c => {
          const active = corruptionType === c.id;
          return (
            <button
              key={c.id}
              onClick={() => setCorruption(c.id as CorruptionId, c.id === 'none' ? 0 : corruptionSeverity || 0.5)}
              style={{
                padding: '3px 8px', borderRadius: 20,
                fontFamily: T.mono, fontSize: T.sz.xs, cursor: 'pointer',
                background: active ? T.flex : T.bgCard,
                color: active ? '#fff' : T.textMuted,
                border: `1px solid ${active ? T.flex : T.border}`,
                transition: 'all 0.15s', outline: 'none',
              }}
            >
              {c.icon} {c.label}
            </button>
          );
        })}
      </div>
      {corruptionType !== 'none' && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textMuted, minWidth: 52 }}>
            Severity
          </span>
          <input
            type="range" min={0} max={1} step={0.05}
            value={corruptionSeverity}
            onChange={e => setCorruption(corruptionType as CorruptionId, Number(e.target.value))}
            style={{ flex: 1, accentColor: T.flex }}
          />
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xs, color: T.flex, minWidth: 30, textAlign: 'right' }}>
            {Math.round(corruptionSeverity * 100)}%
          </span>
        </div>
      )}
    </div>
  );
}
