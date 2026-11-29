// Three colour wheels (highlights, midtones, shadows), shared by every module's Calibrate panel.
// colourWheels(parent, adj, onChange): draws the wheels into parent, reads and writes adj.hl_hue/hl_amt, mid_*, sh_*.
// Drag toward a colour: the distance from the centre is the amount (0..100), the angle the hue (0 red, 120 green, 240 blue).
// Double-click a wheel to reset it. Returns {redraw, reset}.
function colourWheels(parent, adj, onChange, label) {
  const mk = (t, c) => { const e = document.createElement(t); if (c) e.className = c; return e };
  const wrap = mk('div'), head = mk('div', 'lbl2'); head.textContent = label || 'Colour balance'; const wg = mk('div', 'wheels'); wrap.append(head, wg); parent.append(wrap);
  const draws = {};
  [['hl', 'Highlights'], ['mid', 'Midtones'], ['sh', 'Shadows']].forEach(([z, l]) => {
    const c = mk('canvas'); c.width = c.height = 168; const lab = mk('small'), name = mk('span'); name.textContent = l; const w = mk('div', 'wheel'); w.append(c, name, lab); wg.append(w);
    c.setAttribute('aria-label', l + ' colour wheel'); c.dataset.zone = z;
    const R = 84, draw = () => {
      const x = c.getContext('2d'); x.clearRect(0, 0, 168, 168);
      for (let h = 0; h < 360; h += 2) { x.beginPath(); x.moveTo(R, R); x.arc(R, R, R - 2, -(h + 1.5) * Math.PI / 180, -(h - 1.5) * Math.PI / 180); x.closePath(); x.fillStyle = `hsl(${h} 55% 45%)`; x.fill() }
      const g = x.createRadialGradient(R, R, 0, R, R, R - 2); g.addColorStop(0, '#1c1916'); g.addColorStop(1, '#1c191600'); x.fillStyle = g; x.beginPath(); x.arc(R, R, R - 2, 0, 7); x.fill();
      const a = (adj[z + '_amt'] || 0) / 100 * (R - 10), t = -(adj[z + '_hue'] || 0) * Math.PI / 180; x.beginPath(); x.arc(R + a * Math.cos(t), R + a * Math.sin(t), 7, 0, 7); x.lineWidth = 3; x.strokeStyle = '#fff'; x.stroke();
      lab.textContent = adj[z + '_amt'] ? Math.round(adj[z + '_amt']) + ' · ' + Math.round(adj[z + '_hue']) + '°' : 'neutral'
    };
    const set = e => { const r = c.getBoundingClientRect(), k = 168 / r.width, dx = (e.clientX - r.left) * k - R, dy = (e.clientY - r.top) * k - R; adj[z + '_amt'] = Math.min(100, Math.hypot(dx, dy) / (R - 10) * 100); adj[z + '_hue'] = ((-Math.atan2(dy, dx) * 180 / Math.PI) + 360) % 360; draw(); onChange() };
    let on = false; c.addEventListener('pointerdown', e => { on = true; c.setPointerCapture(e.pointerId); set(e) }); c.addEventListener('pointermove', e => { if (on) set(e) }); c.addEventListener('pointerup', () => on = false);
    c.addEventListener('dblclick', () => { adj[z + '_amt'] = 0; adj[z + '_hue'] = 0; draw(); onChange() }); c.title = 'Drag toward a colour; the distance from the centre is the amount. Double-click to reset'; draws[z] = draw; draw()
  });
  return { redraw: () => Object.values(draws).forEach(d => d()), reset: () => { for (const z of ['hl', 'mid', 'sh']) { adj[z + '_amt'] = 0; adj[z + '_hue'] = 0 } Object.values(draws).forEach(d => d()) } };
}
