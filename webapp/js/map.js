// Canvas map renderer: Nairobi S2 cells as rounded squares, facilities as gold diamonds,
// DHS clusters as small dots. Pan / wheel zoom / click hit-testing.

const CELL_DEG = 0.008983;  // ~1 km at the equator in degrees (S2 L12 cell size)

export class MapView {
  constructor(canvas, projection) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.proj = projection;
    this.cells = [];
    this.facilities = [];
    this.clusters = [];
    this.boundaries = [];          // stage 22: county / sub-county / ward rings
    this.showBoundaries = true;
    this.showWards = true;
    this.showFacilities = true;
    this.showBroad = false;        // specialist facilities only until the toggle is on
    this.showClusters = false;
    this.showGrid = true;
    this.selectedId = null;
    this.onPick = null;

    this._drag = null;
    canvas._view = this;          // live handle for tests / debugging
    canvas.addEventListener("mousedown", (e) => { this._drag = { x: e.offsetX, y: e.offsetY, moved: false }; });
    canvas.addEventListener("mousemove", (e) => {
      if (!this._drag) return;
      const dx = e.offsetX - this._drag.x, dy = e.offsetY - this._drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) this._drag.moved = true;
      this.proj.pan(dx, dy);
      this._drag.x = e.offsetX; this._drag.y = e.offsetY;
      this.draw();
    });
    canvas.addEventListener("mouseup", (e) => {
      if (this._drag && !this._drag.moved && this.onPick) this.onPick(this.pick(e.offsetX, e.offsetY));
      this._drag = null;
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const f = e.deltaY < 0 ? 1.25 : 0.8;
      this.proj.zoomBy(f, e.offsetX, e.offsetY);
      this.draw();
    }, { passive: false });

    // Resizing the backing store clears the canvas, and draw() only resizes when
    // the client size no longer matches — so a paint that happened before first
    // layout (clientWidth 0) leaves a blank map forever. Repaint on every resize.
    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => this.draw());
      this._ro.observe(canvas);
    }
    window.addEventListener("resize", () => this.draw());
  }

  // Bounds of the data itself; the first paint that knows the canvas size frames
  // them, and the home button returns here instead of a hard-coded window.
  setExtent(bbox) { this._extent = bbox; this._fitted = false; }

  setCells(cells) { this.cells = cells; }
  setFacilities(f) { this.facilities = f; }
  setClusters(c) { this.clusters = c; }
  setBoundaries(b) { this.boundaries = b || []; }
  setSelected(id) { this.selectedId = id; }

  // Stroke a feature's polygon rings in geographic coords through the projection.
  _strokeRings(rings) {
    const { ctx, proj } = this;
    for (const ring of rings) {
      if (!ring || ring.length < 3) continue;
      ctx.beginPath();
      for (let i = 0; i < ring.length; i++) {
        const [x, y] = proj.project(ring[i][0], ring[i][1]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.stroke();
    }
  }

  // Boundaries by level, skipping ones entirely off-screen.
  _drawLevel(level, style) {
    const { ctx, proj } = this;
    ctx.save();
    ctx.strokeStyle = style.color;
    ctx.lineWidth = style.width;
    if (style.dash) ctx.setLineDash(style.dash);
    for (const f of this.boundaries) {
      if (f.level !== level) continue;
      let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
      for (const ring of f.rings) {
        for (const [lon, lat] of ring) {
          if (lon < minx) minx = lon; if (lon > maxx) maxx = lon;
          if (lat < miny) miny = lat; if (lat > maxy) maxy = lat;
        }
      }
      const [x0, y0] = proj.project(minx, maxy);
      const [x1, y1] = proj.project(maxx, miny);
      if (x1 < -20 || x0 > proj.w + 20 || y1 < -20 || y0 > proj.h + 20) continue;
      this._strokeRings(f.rings);
    }
    ctx.restore();
  }

  pick(px, py) {
    let best = null, bestD = Infinity;
    for (const c of this.cells) {
      const [x, y] = this.proj.project(c.lon, c.lat);
      // px per degree of longitude at the current zoom (mercator x is linear in lon)
      const pxPerDeg = this.proj.w / (this.proj.span / this.proj.zoom);
      const half = Math.max(3, CELL_DEG * pxPerDeg / 2);
      const d = Math.hypot(x - px, y - py);
      if (d < half && d < bestD) { bestD = d; best = c; }
    }
    return best;
  }

  draw() {
    const { ctx, canvas, proj } = this;
    const dpr = window.devicePixelRatio || 1;
    if (!canvas.clientWidth || !canvas.clientHeight) return;   // not laid out yet
    if (canvas.width !== canvas.clientWidth * dpr) {
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      proj.resize(canvas.clientWidth, canvas.clientHeight, dpr);
    }
    if (this._extent && !this._fitted) { proj.fitBounds(this._extent); this._fitted = true; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, proj.w, proj.h);

    // CELL_DEG degrees across, so the square is CELL_DEG * (px per degree) wide.
    const pxPerDeg = proj.w / (proj.span / proj.zoom);
    const cellPx = Math.max(2.5, CELL_DEG * pxPerDeg);

    // subtle graticule every 0.05 deg
    if (this.showGrid) {
      ctx.strokeStyle = "rgba(42, 58, 76, 0.35)";
      ctx.lineWidth = 1;
      const [lon0] = proj.unproject(0, 0);
      const [lon1] = proj.unproject(proj.w, 0);
      for (let lon = Math.floor(lon0 / 0.05) * 0.05; lon <= lon1; lon += 0.05) {
        const x = proj.project(lon, 0)[0];
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, proj.h); ctx.stroke();
      }
      const [, latTop] = proj.unproject(0, 0);
      const [, latBot] = proj.unproject(0, proj.h);
      for (let lat = Math.floor(latBot / 0.05) * 0.05; lat <= latTop; lat += 0.05) {
        const y = proj.project(0, lat)[1];
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(proj.w, y); ctx.stroke();
      }
    }

    // administrative frame, under the data: wards (when zoomed) then sub-counties
    if (this.showBoundaries) {
      if (this.showWards && proj.zoom > 2.2) {
        this._drawLevel(3, { color: "rgba(140, 165, 190, 0.22)", width: 0.6 });
      }
      this._drawLevel(2, { color: "rgba(110, 140, 170, 0.55)", width: 1 });
    }

    // cells
    for (const c of this.cells) {
      const [x, y] = proj.project(c.lon, c.lat);
      if (x < -cellPx || x > proj.w + cellPx || y < -cellPx || y > proj.h + cellPx) continue;
      ctx.fillStyle = c.color ?? "#1b2836";
      const s = cellPx * 0.82;
      if (this.selectedId === c.id) {
        ctx.strokeStyle = "#e8c05a"; ctx.lineWidth = 2.5;
        ctx.strokeRect(x - s / 2 - 2, y - s / 2 - 2, s + 4, s + 4);
      }
      ctx.beginPath();
      ctx.roundRect(x - s / 2, y - s / 2, s, s, Math.min(3, s / 4));
      ctx.fill();
    }

    // county outline on top, so the study area is unmistakable
    if (this.showBoundaries) {
      this._drawLevel(1, { color: "rgba(232, 192, 90, 0.9)", width: 2 });
    }

    // DHS clusters
    if (this.showClusters) {
      ctx.fillStyle = "rgba(95, 208, 138, 0.9)";
      for (const p of this.clusters) {
        const [x, y] = proj.project(p.lon, p.lat);
        ctx.beginPath(); ctx.arc(x, y, 2.5, 0, 2 * Math.PI); ctx.fill();
      }
    }

    // facilities: gold filled diamonds for specialist (T1 psychiatry / T2
    // psychotherapy), small hollow cool diamonds for the broader counselling
    // layer. Broad ones are drawn first so the five that can actually treat
    // never hide behind them.
    if (this.showFacilities) {
      const draw = (f, spec) => {
        const [x, y] = proj.project(f.lon, f.lat);
        if (x < -12 || x > proj.w + 12 || y < -12 || y > proj.h + 12) return;
        const r = spec ? 7 : 4.5;
        ctx.save();
        ctx.translate(x, y); ctx.rotate(Math.PI / 4);
        if (spec) {
          ctx.fillStyle = "#e8c05a";
          ctx.fillRect(-r / 2, -r / 2, r, r);
          ctx.strokeStyle = "#0b1220"; ctx.lineWidth = 1.5;
        } else {
          ctx.strokeStyle = "rgba(143, 180, 217, 0.85)"; ctx.lineWidth = 1.2;
        }
        ctx.strokeRect(-r / 2, -r / 2, r, r);
        ctx.restore();
      };
      for (const f of this.facilities) if (f._spec === false) { if (this.showBroad) draw(f, false); }
      for (const f of this.facilities) if (f._spec !== false) draw(f, true);
    }
  }
}
