import { useMemo, useRef, useEffect } from 'react';
import * as d3 from 'd3';
import { useStore } from '../../store/useStore';

const CLUSTER_COLORS = ['#3b9eff','#22d39a','#ff8c42','#a78bfa','#ff4d6d','#fbbf24','#00d4ff','#f472b6'];

interface Node { id: string; cluster: number; accuracy: number; loss: number; x?: number; y?: number; fx?: number | null; fy?: number | null; }
interface Link { source: string; target: string; weight: number; }

export default function ClientTopologyGraph() {
  const svgRef = useRef<SVGSVGElement>(null);
  const clientMetrics    = useStore(s => s.clientMetrics);
  const similarityMatrix = useStore(s => s.similarityMatrix);
  const clusterAssignments = useStore(s => s.clusterAssignments);

  const { nodes, links } = useMemo(() => {
    const ids = Object.keys(clientMetrics).sort((a, b) => Number(a) - Number(b));
    if (!ids.length) return { nodes: [] as Node[], links: [] as Link[] };

    const nodes: Node[] = ids.map((id, i) => ({
      id, cluster: clusterAssignments[i] ?? 0,
      accuracy: clientMetrics[id]?.accuracy ?? 0,
      loss: clientMetrics[id]?.loss ?? 0,
    }));

    const links: Link[] = [];
    if (similarityMatrix.length) {
      for (let i = 0; i < ids.length; i++) {
        for (let j = i + 1; j < ids.length; j++) {
          const w = similarityMatrix[i]?.[j] ?? 0;
          if (w > 0.1) links.push({ source: ids[i], target: ids[j], weight: w });
        }
      }
    }
    return { nodes, links };
  }, [clientMetrics, similarityMatrix, clusterAssignments]);

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const W = svg.clientWidth || 400;
    const H = svg.clientHeight || 300;
    d3.select(svg).selectAll('*').remove();
    const root = d3.select(svg);

    // Grid background
    const defs = root.append('defs');
    const pat = defs.append('pattern').attr('id', 'tgrid').attr('width', 30).attr('height', 30).attr('patternUnits', 'userSpaceOnUse');
    pat.append('path').attr('d', 'M 30 0 L 0 0 0 30').attr('fill', 'none').attr('stroke', 'rgba(99,140,180,0.06)').attr('stroke-width', 0.5);
    root.append('rect').attr('width', W).attr('height', H).attr('fill', 'url(#tgrid)');

    if (!nodes.length) {
      root.append('text').attr('x', W / 2).attr('y', H / 2)
        .attr('text-anchor', 'middle').attr('fill', 'var(--text-faint)')
        .attr('font-family', 'JetBrains Mono').attr('font-size', 11)
        .text('Waiting for experiment data…');
      return;
    }

    const cx = W / 2, cy = H / 2;
    // Server
    root.append('circle').attr('cx', cx).attr('cy', cy).attr('r', 14)
      .attr('fill', 'var(--bg-elevated)').attr('stroke', 'var(--accent-cyan)').attr('stroke-width', 1.5);
    root.append('text').attr('x', cx).attr('y', cy + 1)
      .attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
      .attr('fill', 'var(--accent-cyan)').attr('font-size', 7).attr('font-family', 'JetBrains Mono').text('SERVER');

    const sim = d3.forceSimulation<Node>(nodes)
      .force('link', d3.forceLink<Node, Link>(links).id(d => d.id).strength(d => d.weight * 0.3).distance(80))
      .force('charge', d3.forceManyBody().strength(-180))
      .force('center', d3.forceCenter(cx, cy))
      .force('collide', d3.forceCollide(28));

    const spokeG = root.append('g');
    const linkG  = root.append('g');
    const nodeG  = root.append('g');

    const linkSel = linkG.selectAll('line').data(links).enter().append('line')
      .attr('stroke', 'rgba(59,158,255,0.15)').attr('stroke-width', d => Math.max(0.5, d.weight * 2));

    const nodeSel = nodeG.selectAll<SVGGElement, Node>('g').data(nodes).enter().append('g').style('cursor', 'pointer');

    nodeSel.append('circle').attr('r', 18)
      .attr('fill', d => `${CLUSTER_COLORS[d.cluster % CLUSTER_COLORS.length]}22`)
      .attr('stroke', d => CLUSTER_COLORS[d.cluster % CLUSTER_COLORS.length])
      .attr('stroke-width', 1.5);

    nodeSel.each(function(d) {
      const arc = d3.arc()({ innerRadius: 18, outerRadius: 22, startAngle: 0, endAngle: d.accuracy * 2 * Math.PI });
      d3.select(this).append('path').attr('d', arc!)
        .attr('fill', d.accuracy > 0.6 ? 'var(--accent-green)' : 'var(--accent-orange)').attr('opacity', 0.85);
    });

    nodeSel.append('text').attr('text-anchor', 'middle').attr('dominant-baseline', 'middle')
      .attr('font-family', 'JetBrains Mono').attr('font-size', 9).attr('font-weight', 700)
      .attr('fill', 'var(--text-primary)').text(d => `C${d.id}`);

    nodeSel.append('text').attr('text-anchor', 'middle').attr('y', 30)
      .attr('font-family', 'JetBrains Mono').attr('font-size', 9)
      .attr('fill', d => d.accuracy > 0.6 ? 'var(--accent-green)' : 'var(--accent-orange)')
      .text(d => `${(d.accuracy * 100).toFixed(0)}%`);

    nodeSel.call(d3.drag<SVGGElement, Node>()
      .on('start', (event, d) => { if (!event.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
      .on('drag',  (event, d) => { d.fx = event.x; d.fy = event.y; })
      .on('end',   (event, d) => { if (!event.active) sim.alphaTarget(0); d.fx = null; d.fy = null; })
    );

    sim.on('tick', () => {
      linkSel
        .attr('x1', d => (d.source as any).x ?? 0).attr('y1', d => (d.source as any).y ?? 0)
        .attr('x2', d => (d.target as any).x ?? 0).attr('y2', d => (d.target as any).y ?? 0);
      nodeSel.attr('transform', d => `translate(${d.x ?? cx},${d.y ?? cy})`);
      spokeG.selectAll('line').data(nodes).join('line')
        .attr('x1', cx).attr('y1', cy)
        .attr('x2', d => d.x ?? cx).attr('y2', d => d.y ?? cy)
        .attr('stroke', d => `${CLUSTER_COLORS[d.cluster % CLUSTER_COLORS.length]}28`)
        .attr('stroke-width', 0.8).attr('stroke-dasharray', '3 4');
    });

    return () => { sim.stop(); };
  }, [nodes, links]);

  return (
    <div className="panel" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="panel-header">
        <span className="dot" style={{ background: 'var(--accent-blue)', boxShadow: '0 0 6px var(--accent-blue)' }} />
        Client Topology
        <span className="mono" style={{ fontSize: 10, color: 'var(--text-faint)', marginLeft: 'auto' }}>
          {nodes.length} clients · {links.length} edges
        </span>
      </div>
      <svg ref={svgRef} style={{ flex: 1, width: '100%' }} />
    </div>
  );
}
