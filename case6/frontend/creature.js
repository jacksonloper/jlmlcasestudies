// Shared canvas drawing for the four-legged creature, used by the case page and the TV view.
// A frame is [torso position, 3x3 rotation (row-major), legs, cargo?], legs = [hip, knee, foot, touching] per limb.
// cargo, when present, is ['pole', base, tip, fallen] or ['ball', position, lost] in world coordinates.

export const LIGHT = {
  grid: '#e5e7eb',
  start: '#191919',
  text: '#6b7280',
  trail: '#257de0',
  leg: '#6b7280',
  footOn: '#257de0',
  footOff: '#9ca3af',
  bodyFill: '#ffffff',
  bodyStroke: '#191919',
  nose: '#257de0',
  cargo: '#f47230',
  cargoLost: '#9ca3af',
};

export const DARK = {
  grid: '#2a2a28',
  start: '#6b6b67',
  text: '#9c9c9c',
  trail: '#338ced',
  leg: '#a8a8a4',
  footOn: '#338ced',
  footOff: '#5c5c58',
  bodyFill: '#191919',
  bodyStroke: '#efefef',
  nose: '#338ced',
  cargo: '#f58a4f',
  cargoLost: '#5c5c58',
};

// The craggy hill of rounds 21-30: the same formula as terrain_height in experiment/sim.py
// (grade 0.10, crag scale 1.0). `base` is the smooth slope alone, which the camera follows.
export const HILL = {
  base: (x) => 0.1 * Math.max(x - 0.6, 0),
  height: (x, y) => {
    const u = Math.min(1, Math.max(0, (x - 0.6) / 0.8));
    const ease = u * u * (3 - 2 * u);
    const crag =
      0.022 * (1 - Math.abs(Math.sin(3.1 * x + 1.9 * y + 0.4))) +
      0.016 * (1 - Math.abs(Math.sin(2.3 * x - 4.7 * y + 1.3))) +
      0.01 * Math.sin(9.7 * x + 0.8) * Math.cos(7.9 * y + 2.1) +
      0.006 * Math.sin(17.3 * x + 5.9 * y + 0.2);
    return 0.1 * Math.max(x - 0.6, 0) + ease * crag;
  },
};

// Draws frame k of F. S is pixels per metre; `horizon` is where the ground under the torso sits
// (fraction of canvas height); `reach` is how many metres of floor grid to draw around the torso.
export function drawCreature(g, cv, F, k, { theme = LIGHT, S = 230, horizon = 0.66, reach = [5, 4], labels = true, ground = null } = {}) {
  const [p, R, legs, cargo] = F[k];
  // on a hill the camera rises with the slope, so the creature stays put on screen
  const cam = [p[0], p[1], ground ? ground.base(p[0]) : 0];
  const gz = (x, y) => (ground ? ground.height(x, y) : 0);
  const u = S / 230; // line widths were tuned at 230 px per metre
  const P = (q) => {
    const dx = q[0] - cam[0];
    const dy = q[1] - cam[1];
    return [cv.width / 2 + (dx - 0.5 * dy) * S, cv.height * horizon - (q[2] - cam[2] + 0.32 * dy) * S];
  };
  const line = (a, b, w, col) => {
    g.strokeStyle = col;
    g.lineWidth = w * u;
    g.lineCap = 'round';
    g.beginPath();
    g.moveTo(...P(a));
    g.lineTo(...P(b));
    g.stroke();
  };
  g.clearRect(0, 0, cv.width, cv.height);
  const [rx, ry] = reach;
  const x0 = Math.floor(cam[0]) - rx;
  const y0 = Math.floor(cam[1]) - ry;
  if (ground) {
    // grid lines every half metre, bent over the terrain
    const curve = (at, n, w, col) => {
      g.strokeStyle = col;
      g.lineWidth = w * u;
      g.lineJoin = 'round';
      g.beginPath();
      for (let i = 0; i <= n; i++) {
        const [x, y] = at(i);
        const q = P([x, y, gz(x, y)]);
        if (i) g.lineTo(...q);
        else g.moveTo(...q);
      }
      g.stroke();
    };
    const step = 0.08;
    for (let x = x0; x <= x0 + 2 * rx; x += 0.5) {
      const major = x === Math.round(x);
      curve((i) => [x, y0 + i * step], Math.round((2 * ry) / step), x === 0 ? 4 : major ? 1.5 : 0.8, x === 0 ? theme.start : theme.grid);
    }
    for (let y = y0; y <= y0 + 2 * ry; y += 0.5) {
      curve((i) => [x0 + i * step, y], Math.round((2 * rx) / step), y === Math.round(y) ? 1.5 : 0.8, theme.grid);
    }
  } else {
    for (let x = x0; x <= x0 + 2 * rx; x++) line([x, y0, 0], [x, y0 + 2 * ry, 0], x === 0 ? 4 : 1.5, x === 0 ? theme.start : theme.grid);
    for (let y = y0; y <= y0 + 2 * ry; y++) line([x0, y, 0], [x0 + 2 * rx, y, 0], 1.5, theme.grid);
  }
  if (labels) {
    g.fillStyle = theme.text;
    g.font = `${26 * u}px system-ui`;
    for (let x = x0; x <= x0 + 2 * rx; x++) {
      const q = P([x, cam[1] - 1.6, gz(x, cam[1] - 1.6)]);
      g.fillText(`${x} m`, q[0] - 18 * u, q[1] + 30 * u);
    }
  }
  g.strokeStyle = theme.trail;
  g.lineWidth = 3 * u;
  g.setLineDash([8 * u, 8 * u]);
  g.beginPath();
  for (let i = 0; i <= k; i++) {
    const q = P([F[i][0][0], F[i][0][1], gz(F[i][0][0], F[i][0][1])]);
    if (i) g.lineTo(...q);
    else g.moveTo(...q);
  }
  g.stroke();
  g.setLineDash([]);
  const Wd = (lx, ly, lz) => [
    p[0] + R[0] * lx + R[1] * ly + R[2] * lz,
    p[1] + R[3] * lx + R[4] * ly + R[5] * lz,
    p[2] + R[6] * lx + R[7] * ly + R[8] * lz,
  ];
  const drawLeg = (i) => {
    const L = legs[i];
    line(L[0], L[1], 16, theme.leg);
    line(L[1], L[2], 12, theme.leg);
    const q = P(L[2]);
    g.fillStyle = L[3] ? theme.footOn : theme.footOff;
    g.beginPath();
    g.arc(q[0], q[1], 11 * u, 0, 7);
    g.fill();
  };
  const body = () => {
    const c = [[0.32, 0.13], [0.32, -0.13], [-0.32, -0.13], [-0.32, 0.13]];
    for (const z of [-0.05, 0.05]) {
      g.beginPath();
      c.forEach((v, i) => {
        const q = P(Wd(v[0], v[1], z));
        if (i) g.lineTo(...q);
        else g.moveTo(...q);
      });
      g.closePath();
      g.fillStyle = theme.bodyFill;
      g.fill();
      g.strokeStyle = theme.bodyStroke;
      g.lineWidth = 4 * u;
      g.stroke();
    }
    c.forEach((v) => line(Wd(v[0], v[1], -0.05), Wd(v[0], v[1], 0.05), 4, theme.bodyStroke));
    line(Wd(0.32, 0, 0), Wd(0.46, 0, 0), 8, theme.nose);
  };
  const rightFirst = R[4] >= -0.2;
  (rightFirst ? [1, 3] : [0, 2]).forEach(drawLeg);
  body();
  (rightFirst ? [0, 2] : [1, 3]).forEach(drawLeg);
  if (cargo && cargo[0] === 'pole') {
    const col = cargo[3] ? theme.cargoLost : theme.cargo;
    line(cargo[1], cargo[2], 7, col);
    const q = P(cargo[2]);
    g.fillStyle = col;
    g.beginPath();
    g.arc(q[0], q[1], 9 * u, 0, 7);
    g.fill();
  }
  if (cargo && cargo[0] === 'ball') {
    // the dish rim: a circle of radius 0.09 m on the torso's top face
    g.strokeStyle = theme.bodyStroke;
    g.lineWidth = 3 * u;
    g.beginPath();
    for (let i = 0; i <= 32; i++) {
      const a = (i / 32) * 2 * Math.PI;
      const q = P(Wd(0.09 * Math.cos(a), 0.09 * Math.sin(a), 0.05));
      if (i) g.lineTo(...q);
      else g.moveTo(...q);
    }
    g.stroke();
    const q = P(cargo[1]);
    g.fillStyle = cargo[2] ? theme.cargoLost : theme.cargo;
    g.beginPath();
    g.arc(q[0], q[1], 0.022 * S, 0, 7);
    g.fill();
  }
}
