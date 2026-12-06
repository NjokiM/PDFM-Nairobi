// Web Mercator projection helpers, sized to a canvas.

export function makeProjection({ centerX = 36.82, centerY = -1.29, span = 0.5 } = {}) {
  const R = 6378137;
  const merc = (lon, lat) => [R * (lon * Math.PI / 180), R * Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360))];

  return {
    centerX, centerY, span,   // span: degrees of longitude visible at zoom 1
    zoom: 1, w: 0, h: 0, dpr: 1,

    resize(w, h, dpr) { this.w = w; this.h = h; this.dpr = dpr; },

    // degrees -> pixels
    project(lon, lat) {
      const [mx, my] = merc(lon, lat);
      const [cx, cy] = merc(this.centerX, this.centerY);
      // span is DEGREES of longitude; Mercator x is metres, so the scale is
      // pixels per metre over the visible width: w / (span_rad * R).
      const scale = (this.w * this.zoom) / (this.span * Math.PI / 180 * R);
      return [this.w / 2 + (mx - cx) * scale, this.h / 2 - (my - cy) * scale];
    },

    // pixels -> degrees
    unproject(px, py) {
      const [cx, cy] = merc(this.centerX, this.centerY);
      // span is DEGREES of longitude; Mercator x is metres, so the scale is
      // pixels per metre over the visible width: w / (span_rad * R).
      const scale = (this.w * this.zoom) / (this.span * Math.PI / 180 * R);
      const mx = cx + (px - this.w / 2) / scale;
      const my = cy - (py - this.h / 2) / scale;
      const lon = mx / R * 180 / Math.PI;
      const lat = (2 * Math.atan(Math.exp(my / R)) - Math.PI / 2) * 180 / Math.PI;
      return [lon, lat];
    },

    pan(dx, dy) {
      const degPerPx = (this.span / this.zoom) / this.w;
      this.centerX -= dx * degPerPx;
      this.centerY += dy * degPerPx;
    },

    zoomBy(f, px, py) {
      const [lon0, lat0] = this.unproject(px, py);
      this.zoom = Math.min(24, Math.max(0.4, this.zoom * f));
      const [lon1, lat1] = this.unproject(px, py);
      this.centerX += lon0 - lon1;
      this.centerY += lat0 - lat1;
    },

    // Frame a geographic bbox: centre on it and pick the span that holds it with
    // padding, whatever the canvas aspect. The old fixed span (0.5 deg centred on
    // 36.82) cut the county's eastern edge — the data reaches 37.09E — and left
    // dead space above, so the extent now comes from the data.
    fitBounds({ minLon, minLat, maxLon, maxLat, pad = 0.06 }) {
      if (!(this.w > 0) || !(this.h > 0)) return;
      const [x0, y1] = merc(minLon, maxLat);
      const [x1, y0] = merc(maxLon, minLat);
      this.centerX = ((x0 + x1) / 2) / R * 180 / Math.PI;
      this.centerY = (2 * Math.atan(Math.exp(((y0 + y1) / 2) / R)) - Math.PI / 2) * 180 / Math.PI;
      const needM = Math.max(x1 - x0, (y1 - y0) * (this.h / this.w));   // metres visible
      this.span = (needM * (1 + pad)) / R * 180 / Math.PI;              // degrees of longitude
      this.zoom = 1;
      this._fit = { minLon, minLat, maxLon, maxLat, pad };
    },

    reset() {
      if (this._fit) { this.fitBounds(this._fit); return; }
      this.centerX = 36.82; this.centerY = -1.29; this.zoom = 1;
    },
  };
}
