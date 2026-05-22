import { useEffect, useRef, useState, useCallback } from 'react';
import { useDemoStore } from '../store/useDemoStore';
import { T, clientColor } from '../theme';

const W = 420, H = 165;
const SERVER = { x: W / 2, y: 32 };
const CLIENTS = [
  { id: 'A', x: 26,      y: H - 24 },
  { id: 'B', x: 112,     y: H - 24 },
  { id: 'C', x: W / 2,   y: H - 24 },
  { id: 'D', x: W - 112, y: H - 24 },
  { id: 'E', x: W - 26,  y: H - 24 },
];

type Phase = 'idle' | 'upload' | 'aggregate' | 'distribute';

export default function TrainingAnimator() {
  const { activeClient, animationRound, trainingLog, isReplaying, setAnimationRound, setReplaying } = useDemoStore();
  const [phase, setPhase] = useState<Phase>('idle');
  const [visMethod, setVisMethod] = useState<'fedavg' | 'flex'>('flex');
  const timersRef = useRef<ReturnType<typeof setTimeout>[]>([]);
  const replayRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const totalRounds = trainingLog?.rounds.length ?? 15;

  const clear = () => { timersRef.current.forEach(clearTimeout); timersRef.current = []; };

  const runPhase = useCallback(() => {
    clear();
    setPhase('upload');
    timersRef.current = [
      setTimeout(() => setPhase('aggregate'),  850),
      setTimeout(() => setPhase('distribute'), 1700),
      setTimeout(() => setPhase('idle'),       2550),
    ];
  }, []);

  useEffect(() => { runPhase(); }, [animationRound, runPhase]);

  useEffect(() => {
    if (!isReplaying) return;
    let cur = animationRound;
    const step = () => {
      cur = cur >= totalRounds ? 1 : cur + 1;
      setAnimationRound(cur);
      runPhase();
      if (cur < totalRounds) replayRef.current = setTimeout(step, 2700);
      else setReplaying(false);
    };
    replayRef.current = setTimeout(step, 500);
    return () => {
      if (replayRef.current) clearTimeout(replayRef.current);
      clear();
    };
  }, [isReplaying]); // eslint-disable-line

  const phaseLabel = { upload: 'Uploading local updates…', aggregate: 'Aggregating at server…', distribute: 'Broadcasting global model…', idle: '' }[phase];

  return (
    <div style={{ borderRadius: 12, padding: 12, background: T.bgCard, border: `1px solid ${T.border}` }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
            <span style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, letterSpacing: '0.12em' }}>
            FEDERATED ROUND {animationRound} / {totalRounds}
            </span>
            <div style={{ display: 'flex', background: T.bgBase, borderRadius: 4, overflow: 'hidden', border: `1px solid ${T.borderH}` }}>
                <button onClick={() => setVisMethod('fedavg')} style={{ padding: '2px 6px', fontSize: 9, fontFamily: T.mono, cursor: 'pointer', outline: 'none', border: 'none', background: visMethod === 'fedavg' ? T.fedavg : 'transparent', color: visMethod === 'fedavg' ? '#fff' : T.textMuted }}>FedAvg</button>
                <button onClick={() => setVisMethod('flex')} style={{ padding: '2px 6px', fontSize: 9, fontFamily: T.mono, cursor: 'pointer', outline: 'none', border: 'none', background: visMethod === 'flex' ? T.flex : 'transparent', color: visMethod === 'flex' ? '#fff' : T.textMuted }}>FLEX</button>
            </div>
            <span style={{ fontFamily: T.mono, fontSize: 8, color: T.textFaint }}>
                {visMethod === 'fedavg' ? '→ Destructive Averaging Collapse' : '→ Preserving Specialized Representations'}
            </span>
        </div>
        <button
          onClick={() => setReplaying(!isReplaying)}
          style={{
            fontFamily: T.mono, fontSize: T.sz.xs, cursor: 'pointer',
            padding: '3px 10px', borderRadius: 6, outline: 'none',
            background: isReplaying ? `${T.flex}28` : T.bgBase,
            color: T.flex, border: `1px solid ${T.borderH}`,
            transition: 'background 0.15s',
          }}
        >
          {isReplaying ? '⏸ Pause' : '▶ Replay'}
        </button>
      </div>

      {/* SVG */}
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block' }}>
        {/* Edges */}
        {CLIENTS.map(c => (
          <line key={c.id} x1={c.x} y1={c.y} x2={SERVER.x} y2={SERVER.y}
            stroke={c.id === activeClient ? clientColor(c.id) : 'rgba(51,65,85,0.35)'}
            strokeWidth={c.id === activeClient ? 1.6 : 0.8}
            strokeDasharray={phase !== 'idle' ? '5 4' : '0'}
          />
        ))}

        {/* Upload particles */}
        {phase === 'upload' && CLIENTS.map((c, i) => (
          <circle key={`u${c.id}`} r={3.5} fill={clientColor(c.id)} opacity={0.9}>
            <animateMotion dur="0.82s" begin={`${i * 0.06}s`} repeatCount="1" fill="freeze"
              path={`M${c.x},${c.y} L${SERVER.x},${SERVER.y}`} />
          </circle>
        ))}

        {/* Distribute particles */}
        {phase === 'distribute' && CLIENTS.map((c, i) => (
          <circle key={`d${c.id}`} r={3.5} fill={visMethod === 'fedavg' ? '#94a3b8' : clientColor(c.id)} opacity={0.85}>
            <animateMotion dur="0.82s" begin={`${i * 0.06}s`} repeatCount="1" fill="freeze"
              path={`M${SERVER.x},${SERVER.y} L${c.x},${c.y}`} />
          </circle>
        ))}

        {/* Server */}
        <circle cx={SERVER.x} cy={SERVER.y} r={phase === 'aggregate' ? 17 : 13}
          fill={visMethod === 'fedavg' ? (phase === 'aggregate' ? '#94a3b8' : `${T.flex}14`) : (phase === 'aggregate' ? `${T.flex}30` : `${T.flex}14`)} 
          stroke={visMethod === 'fedavg' ? '#64748b' : T.flex}
          strokeWidth={phase === 'aggregate' ? 2.5 : 1.2}
          style={{ transition: 'all 0.3s ease' }} />
        {phase === 'aggregate' && (
          <circle cx={SERVER.x} cy={SERVER.y} fill="none" stroke={visMethod === 'fedavg' ? '#94a3b8' : T.flex} strokeWidth={1} opacity={0.3}>
            <animate attributeName="r" values="14;28;14" dur="0.85s" repeatCount="indefinite" />
            <animate attributeName="opacity" values="0.3;0;0.3" dur="0.85s" repeatCount="indefinite" />
          </circle>
        )}
        <text x={SERVER.x} y={SERVER.y + 1} textAnchor="middle" dominantBaseline="middle"
          fill={visMethod === 'fedavg' ? (phase === 'aggregate' ? '#fff' : '#64748b') : T.flex} fontSize={8} fontFamily="monospace" fontWeight="bold">SVR</text>

        {/* Clients */}
        {CLIENTS.map(c => {
          const active = c.id === activeClient;
          const cc = clientColor(c.id);
          return (
            <g key={c.id}>
              {active && (
                <circle cx={c.x} cy={c.y} fill="none" stroke={cc} strokeWidth={1} opacity={0.25}>
                  <animate attributeName="r" values="11;20;11" dur="1.4s" repeatCount="indefinite" />
                  <animate attributeName="opacity" values="0.25;0;0.25" dur="1.4s" repeatCount="indefinite" />
                </circle>
              )}
              {/* FLEX outer shell / FedAvg base core */}
              <circle cx={c.x} cy={c.y} r={active ? 14 : 11}
                fill={visMethod === 'fedavg' ? (phase === 'distribute' ? '#94a3b8' : `${cc}16`) : `${cc}16`} 
                stroke={visMethod === 'fedavg' ? (phase === 'distribute' ? '#64748b' : cc) : cc} 
                strokeWidth={visMethod === 'flex' ? 2.5 : (active ? 2 : 1)}
                style={{ transition: 'all 0.3s ease' }} />
              <text x={c.x} y={c.y + 1} textAnchor="middle" dominantBaseline="middle"
                fill={visMethod === 'fedavg' && phase === 'distribute' ? '#1e293b' : cc} fontSize={8} fontFamily="monospace" fontWeight="bold">{c.id}</text>
            </g>
          );
        })}

        {/* Phase label */}
        <text x={W / 2} y={H / 2 - 6} textAnchor="middle"
          fill="rgba(100,116,139,0.45)" fontSize={9} fontFamily="monospace">{phaseLabel}</text>
      </svg>

      {/* Scrubber */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 6 }}>
        <span style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, minWidth: 18 }}>R1</span>
        <input type="range" min={1} max={totalRounds} value={animationRound}
          onChange={e => setAnimationRound(Number(e.target.value))}
          style={{ flex: 1, accentColor: T.flex, height: 4 }} />
        <span style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, minWidth: 26 }}>
          R{totalRounds}
        </span>
      </div>
    </div>
  );
}
