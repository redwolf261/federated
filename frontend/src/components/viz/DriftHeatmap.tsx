import { useMemo, useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { useStore } from '../../store/useStore';

export default function DriftHeatmap() {
  const svgRef = useRef<SVGSVGElement>(null);
  const similarityMatrix = useStore(s => s.similarityMatrix);
  const clientMetrics    = useStore(s => s.clientMetrics);

  const clientIds = useMemo(() =>
    Object.keys(clientMetrics).sort((a, b) => Number(a) - Number(b)),
    [clientMetrics]
  );

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg || !similarityMatrix.length || !clientIds.length) {
      d3.select(svg).selectAll('*').remove();
      if (svg) {
        const W = svg.clientWidth || 260;
        const H = svg.clientHeight || 260;
        d3.select(svg).append('text')
          .attr('x', W / 2).attr('y', H / 2)
          .attr('text-anchor', 'middle').attr('fill', 'var(--text-faint)')
          .attr('font-family', 'JetBrains Mono').attr('font-size', 10)
          .text('No similarity data');
      }
      return;
    }

    const W = svg.clientWidth || 260;
    const H = svg.clientHeight || 260;
    const margin = { top: 20, right: 8, bottom: 8, left: 22 };
    const innerW = W - margin.left - margin.right;
    const innerH = H - margin.top - margin.bottom;
    const n = clientIds.length;
    const cellW = innerW / n;
    const cellH = innerH / n;

    d3.select(svg).selectAll('*').remove();
    const g = d3.select(svg).append('g').attr('transform', `translate(${margin.left},${margin.top})`);

    // Color scale: low similarity = red, high = blue
    const color = d3.scaleSequential(d3.interpolateRdYlBu).domain([0, 1]);

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const val = similarityMatrix[i]?.[j] ?? 0;
        g.append('rect')
          .attr('x', j * cellW).attr('y', i * cellH)
          .attr('width', cellW - 1).attr('height', cellH - 1)
          .attr('fill', color(val))
          .attr('rx', 2)
          .append('title').text(`C${clientIds[i]} ↔ C${clientIds[j]}: ${val.toFixed(3)}`);

        if (cellW > 22 && cellH > 22) {
          g.append('text')
            .attr('x', j * cellW + cellW / 2).attr('y', i * cellH + cellH / 2)
            .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
            .attr('font-family', 'JetBrains Mono').attr('font-size', Math.min(cellW * 0.35, 9))
            .attr('fill', val > 0.5 ? '#000' : '#fff').attr('opacity', 0.7)
            .text(val.toFixed(2));
        }
      }
    }

    // Axes labels
    clientIds.forEach((id, i) => {
      g.append('text').attr('x', i * cellW + cellW / 2).attr('y', -5)
        .attr('text-anchor', 'middle').attr('font-family', 'JetBrains Mono')
        .attr('font-size', 8).attr('fill', 'var(--text-faint)').text(`C${id}`);
      g.append('text').attr('x', -4).attr('y', i * cellH + cellH / 2)
        .attr('text-anchor', 'end').attr('dominant-baseline', 'middle')
        .attr('font-family', 'JetBrains Mono').attr('font-size', 8)
        .attr('fill', 'var(--text-faint)').text(`C${id}`);
    });

  }, [similarityMatrix, clientIds]);

  return (
    <div className="panel" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="panel-header">
        <span className="dot" style={{ background: 'var(--accent-red)', boxShadow: '0 0 6px var(--accent-red)' }} />
        Drift Heatmap
        <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', marginLeft: 'auto' }}>
          cosine similarity
        </span>
      </div>
      <svg ref={svgRef} style={{ flex: 1, width: '100%' }} />
    </div>
  );
}
