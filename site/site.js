/* Vollum website: charts, tables and small interactions.
 * The numbers come from vollum-math.js; this file only draws them.
 */
{
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 0) => x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
  const minus = (s) => String(s).replace(/-/g, "\u2212");
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const dateLabel = (iso, year = true) => {
    const [y, m, d] = iso.split("-").map(Number);
    return `${d} ${MONTHS[m - 1]}${year ? ` ${y}` : ""}`;
  };
  const scale = (d0, d1, r0, r1) => (v) => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
  function ticks(lo, hi, n = 5) {
    const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => s >= raw * 0.999);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const path = (pts) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");

  /* ------------------------------------------------------------ code colors */
  function highlight(pre) {
    const src = pre.textContent;
    const re = /(#[^\n]*)|("[^"\n]*"|'[^'\n]*')|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|\b(import|from|as|for|in|def|return|with|if|else|None|True|False)\b/g;
    let out = "", last = 0, m;
    while ((m = re.exec(src))) {
      out += esc(src.slice(last, m.index));
      const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "n" : "k";
      out += `<span class="${cls}">${esc(m[0])}</span>`;
      last = re.lastIndex;
    }
    pre.innerHTML = out + esc(src.slice(last));
  }
  document.querySelectorAll(".code pre, pre.out").forEach(highlight);

  /* ------------------------------------------------------------ copy */
  async function copy(button, text) {
    const label = button.textContent;
    try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; }
    catch { button.textContent = "Select and copy"; }
    setTimeout(() => { button.textContent = label; }, 1600);
  }
  document.querySelectorAll(".copy").forEach((b) => b.addEventListener("click", () => copy(b, $(b.dataset.for).textContent)));
  document.querySelectorAll(".copy-inline").forEach((b) => b.addEventListener("click", () => copy(b, b.dataset.copy)));

  /* ------------------------------------------------------------ svg helpers */
  function el(parent, name, attrs = {}, text) {
    const node = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text != null) node.textContent = text;
    parent.appendChild(node);
    return node;
  }
  const clear = (svg) => { while (svg.firstChild) svg.firstChild.remove(); };
  function size(svg) {
    const w = Math.max(280, svg.clientWidth || svg.parentNode.clientWidth);
    const h = +svg.getAttribute("height");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    return [w, h];
  }

  const E = VM.EXPIRIES;
  const MOTION = !matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------------------------------------ hover readouts */
  // fn(px, py) returns null to hide, or { html, x, y, marks(group) } in the svg's own pixels
  function hover(svg, fn) {
    const host = svg.parentNode;
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.setAttribute("aria-hidden", "true");
    host.appendChild(tip);
    const hide = () => { tip.classList.remove("on"); svg.querySelector(".hov")?.remove(); svg._leave?.(); };
    svg.addEventListener("pointermove", (ev) => {
      const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
      const sx = (vb && vb.width ? vb.width : r.width) / r.width, sy = (vb && vb.height ? vb.height : r.height) / r.height;
      const px = (ev.clientX - r.left) * sx, py = (ev.clientY - r.top) * sy;
      const out = fn(px, py);
      svg.querySelector(".hov")?.remove();
      if (!out) { hide(); return; }
      const g = el(svg, "g", { class: "hov" });
      out.marks?.(g);
      tip.innerHTML = out.html;
      tip.classList.add("on");
      const hr = host.getBoundingClientRect();
      const ox = r.left - hr.left + out.x / sx, oy = r.top - hr.top + out.y / sy;
      const tw = tip.offsetWidth, th = tip.offsetHeight;
      let left = ox + 14, top = oy - th - 12;
      if (left + tw > hr.width) left = ox - tw - 14;
      if (top < 0) top = oy + 16;
      tip.style.left = `${Math.max(0, left)}px`;
      tip.style.top = `${top}px`;
    });
    svg.addEventListener("pointerleave", hide);
  }
  const yearsToDate = (t) => {
    const d = new Date(Date.UTC(2027, 0, 15, 16) + t * 365 * 86400000);
    return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
  };

  /* ------------------------------------------------------------ the market tape */
  {
    const item = (e) => `<span><b>${dateLabel(e.iso)}</b> F <i>${fmt(e.forward, 2)}</i> ATM <i>${pct(e.atm, 2)}</i> ${e.quotes.length} quotes</span>`;
    const once = E.map(item).join("") + `<span><b>SSVI</b> \u03c1 <i>\u22120.6931</i> \u03b7 <i>1.105</i> \u03b3 <i>0.4015</i></span><span><b>Fit</b> 289 quotes, rms <i>0.16</i>, worst <i>0.49</i> vol points</span>`;
    const track = $("tape");
    track.innerHTML = once + `<span aria-hidden="true" style="display:contents">${once}</span>`;
  }

  /* ------------------------------------------------------------ hero: six smiles, gilt on oxblood */
  function hero() {
    const svg = $("hero"), W = 560, H = 400, L = 92, R = 44, T = 16, B = 36;
    const k0 = -0.32, k1 = 0.18, n = 140;
    const x = scale(k0, k1, L, W - R), y = scale(0.12, 0.38, H - B, T);
    for (const v of [0.15, 0.2, 0.25, 0.3, 0.35]) {
      el(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "g", "stroke-opacity": 0.16 });
      el(svg, "text", { x: W - R + 8, y: y(v) + 4 }, `${v * 100}%`);
    }
    el(svg, "line", { x1: x(0), x2: x(0), y1: T, y2: H - B, class: "g", "stroke-opacity": 0.4, "stroke-dasharray": "4 4" });
    el(svg, "text", { x: x(0), y: H - B + 22, "text-anchor": "middle" }, "at the money");
    el(svg, "text", { x: L, y: H - B + 22 }, "low strikes");
    el(svg, "text", { x: W - R, y: H - B + 22, "text-anchor": "end" }, "high strikes");
    const labelY = E.map((e) => y(VM.vol(k0, e)) + 4);
    for (let i = 1; i < labelY.length; i++) labelY[i] = Math.max(labelY[i], labelY[i - 1] + 17);
    E.forEach((e, i) => {
      const pts = [];
      for (let j = 0; j < n; j++) { const k = k0 + (k1 - k0) * j / (n - 1); pts.push([x(k), y(VM.vol(k, e))]); }
      el(svg, "path", { d: path(pts), class: "g smile", fill: "none", "stroke-width": i ? 1.6 : 2.4,
        "stroke-opacity": (1 - 0.13 * i).toFixed(2), pathLength: 1000, style: `animation-delay:${i * 0.12}s` });
      el(svg, "text", { x: L - 10, y: labelY[i], "text-anchor": "end", class: "lab pop", "fill-opacity": (1 - 0.1 * i).toFixed(2) }, dateLabel(e.iso, false));
    });
    el(svg, "circle", { cx: x(0), cy: y(E[0].atm), r: 6, style: "fill:#B89155;stroke:var(--field);stroke-width:2", class: "pop" });
    const paths = [...svg.querySelectorAll(".smile")], labs = [...svg.querySelectorAll(".lab")];
    svg._leave = () => { paths.forEach((p) => p.classList.remove("hot", "dim")); labs.forEach((l) => l.removeAttribute("style")); };
    hover(svg, (px, py) => {
      if (px < L || px > W - R) return null;
      const k = k0 + (px - L) / (W - R - L) * (k1 - k0);
      let best = 0, gap = 1e9;
      E.forEach((e, i) => { const d = Math.abs(y(VM.vol(k, e)) - py); if (d < gap) { gap = d; best = i; } });
      if (gap > 40) { svg._leave(); return null; }
      const e = E[best], v = VM.vol(k, e);
      paths.forEach((p, i) => { p.classList.toggle("hot", i === best); p.classList.toggle("dim", i !== best); });
      labs.forEach((l, i) => { l.style.fillOpacity = i === best ? 1 : 0.35; });
      return {
        x: px, y: y(v),
        html: `<b>${dateLabel(e.iso)}</b><br>k = ${minus(k.toFixed(3))}, vol ${pct(v, 2)}<br>at the money ${pct(e.atm, 2)}`,
        marks: (g) => el(g, "circle", { cx: px, cy: y(v), r: 5, style: "fill:#E2C48F;stroke:var(--field);stroke-width:2" }),
      };
    });
  }

  /* ------------------------------------------------------------ explorer */
  let current = 1;
  const picker = $("picker");
  picker.innerHTML = E.map((e, i) =>
    `<li><button type="button" id="exp-${i}" data-i="${i}" aria-pressed="${i === current}">${dateLabel(e.iso)}</button></li>`).join("");
  picker.addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    current = +b.dataset.i;
    picker.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    try { localStorage.setItem("vollum-site-expiry", current); } catch {}
    explore(true);
  });
  try { const saved = +localStorage.getItem("vollum-site-expiry"); if (saved >= 0 && saved < E.length && localStorage.getItem("vollum-site-expiry") !== null) { current = saved; picker.querySelectorAll("button").forEach((x, i) => x.setAttribute("aria-pressed", i === current)); } } catch {}

  function smile(e, animate) {
    const svg = $("smile"); clear(svg);
    const [W, H] = size(svg), L = 52, R = 92, T = 16, B = 44;
    const Ks = e.quotes.map((q) => q[0]), vs = e.quotes.map((q) => q[1]);
    const kLo = Math.min(...Ks), kHi = Math.max(...Ks), padK = (kHi - kLo) * 0.04;
    const x0 = kLo - padK, x1 = kHi + padK;
    const fit = [];
    for (let j = 0; j < 160; j++) { const K = x0 + (x1 - x0) * j / 159; fit.push([K, VM.vol(Math.log(K / e.forward), e)]); }
    const all = vs.concat(fit.map((p) => p[1]));
    const yLo = Math.min(...all) - 0.01, yHi = Math.max(...all) + 0.01;
    const x = scale(x0, x1, L, W - R), y = scale(yLo, yHi, H - B, T);
    for (const v of ticks(yLo, yHi, 6)) {
      el(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" });
      el(svg, "text", { x: L - 8, y: y(v) + 5, "text-anchor": "end" }, `${Math.round(v * 100)}%`);
    }
    el(svg, "line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" });
    for (const K of ticks(x0, x1, W < 520 ? 3 : 6)) {
      el(svg, "text", { x: x(K), y: H - B + 22, "text-anchor": "middle" }, fmt(K));
    }
    el(svg, "text", { x: W - R, y: H - 4, "text-anchor": "end" }, "strike");
    el(svg, "line", { x1: x(e.forward), x2: x(e.forward), y1: T, y2: H - B, class: "fwd" });
    el(svg, "text", { x: x(e.forward) + 6, y: T + 12 }, `forward ${fmt(e.forward)}`);
    const order = [...e.quotes].sort((a, b) => a[0] - b[0]);
    order.forEach(([K, v], i) => el(svg, "circle", { cx: x(K), cy: y(v), r: 3, class: animate ? "market pop" : "market", style: animate ? `animation-delay:${(0.15 + i * 0.012).toFixed(3)}s` : "" }));
    el(svg, "path", { d: path(fit.map(([K, v]) => [x(K), y(v)])), class: animate ? "model draw" : "model", pathLength: 1 });
    el(svg, "circle", { cx: x(e.forward), cy: y(e.atm), r: 6, class: animate ? "brass pop" : "brass", style: animate ? "animation-delay:.8s" : "" });
    const end = fit[fit.length - 1];
    el(svg, "text", { x: x(end[0]) + 8, y: y(end[1]) + 5, class: "l-model" }, "SSVI fit");
    const first = e.quotes.reduce((a, b) => (b[0] < a[0] ? b : a));
    el(svg, "text", { x: x(first[0]) + 14, y: y(first[1]) - 8, class: "l-ink" }, "mid quotes");
    svg._fn = (px) => {
      if (px < L || px > W - R) return null;
      const K = x0 + (px - L) / (W - R - L) * (x1 - x0), v = VM.vol(Math.log(K / e.forward), e);
      let q = null, gap = 1e9;
      for (const p of e.quotes) { const d = Math.abs(x(p[0]) - px); if (d < gap) { gap = d; q = p; } }
      const near = gap < 10 ? q : null;
      const fitAt = near ? VM.vol(Math.log(near[0] / e.forward), e) : v;
      const diff = near ? (fitAt - near[1]) * 100 : 0;
      return {
        x: near ? x(near[0]) : px, y: y(near ? near[1] : v),
        html: near
          ? `<b>Strike ${fmt(near[0])}</b><br>quote ${pct(near[1], 2)}, fit ${pct(fitAt, 2)}<br>fit ${diff >= 0 ? "above" : "below"} by ${Math.abs(diff).toFixed(2)} vol points`
          : `<b>Strike ${fmt(K)}</b><br>fitted vol ${pct(v, 2)}<br>${(K / e.forward * 100).toFixed(1)}% of the forward`,
        marks: (g) => {
          const cx = near ? x(near[0]) : px;
          el(g, "line", { x1: cx, x2: cx, y1: T, y2: H - B, class: "cross" });
          el(g, "circle", { cx, cy: y(fitAt), r: 5, class: "dot" });
          if (near) el(g, "circle", { cx, cy: y(near[1]), r: 5, class: "dot ink" });
        },
      };
    };
  }

  function density(e, d, animate) {
    const svg = $("dens"); clear(svg);
    const [W, H] = size(svg), L = 16, R = 16, T = 16, B = 44;
    const lo = d.quantile(0.003), hi = d.quantile(0.997);
    const pts = d.K.map((K, i) => [K, d.pdf[i]]).filter(([K]) => K >= lo && K <= hi);
    const top = Math.max(...pts.map((p) => p[1])) * 1.12;
    const x = scale(lo, hi, L, W - R), y = scale(0, top, H - B, T);
    const q = [0.1, 0.5, 0.9].map((p) => d.quantile(p));
    const band = pts.filter(([K]) => K >= q[0] && K <= q[2]);
    el(svg, "path", { d: `${path(band.map(([K, p]) => [x(K), y(p)]))}L${x(q[2]).toFixed(1)},${y(0)}L${x(q[0]).toFixed(1)},${y(0)}Z`, class: animate ? "area grow" : "area" });
    el(svg, "line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" });
    el(svg, "path", { d: path(pts.map(([K, p]) => [x(K), y(p)])), class: animate ? "model draw" : "model", pathLength: 1 });
    q.forEach((K, i) => {
      el(svg, "line", { x1: x(K), x2: x(K), y1: H - B, y2: H - B + 6, class: "axis" });
      el(svg, "text", { x: x(K), y: H - B + 22, "text-anchor": i === 0 ? "end" : i === 2 ? "start" : "middle", class: i === 1 ? "l-ink" : "" }, fmt(K));
    });
    el(svg, "text", { x: x(q[1]), y: H - 4, "text-anchor": "middle" }, "10%, median and 90%");
    el(svg, "line", { x1: x(e.forward), x2: x(e.forward), y1: T, y2: H - B, class: "fwd" });
    el(svg, "text", { x: x(e.forward) + 6, y: T + 12 }, "forward");
    const cdfAt = (K) => {
      let i = 1;
      while (i < d.K.length - 1 && d.K[i] < K) i++;
      const f = (K - d.K[i - 1]) / (d.K[i] - d.K[i - 1]);
      return [d.cdf[i - 1] + f * (d.cdf[i] - d.cdf[i - 1]), d.pdf[i - 1] + f * (d.pdf[i] - d.pdf[i - 1])];
    };
    svg._fn = (px) => {
      if (px < L || px > W - R) return null;
      const K = lo + (px - L) / (W - R - L) * (hi - lo), [c, p] = cdfAt(K);
      return {
        x: px, y: y(p),
        html: `<b>${fmt(K)}</b> at ${dateLabel(e.iso)}<br>${pct(c, 1)} chance of ending below<br>${pct(1 - c, 1)} chance of ending above`,
        marks: (g) => { el(g, "line", { x1: px, x2: px, y1: y(p), y2: H - B, class: "cross" }); el(g, "circle", { cx: px, cy: y(p), r: 5, class: "dot" }); },
      };
    };
  }

  function explore(animate = false) {
    const e = E[current], d = VM.density(e), err = VM.errors(e);
    $("smile-title").textContent = `${dateLabel(e.iso)}: the fit stays within ${err.worst.toFixed(2)} vol points of all ${e.quotes.length} quotes`;
    $("dens-title").textContent = `The middle 80% of outcomes lies between ${fmt(d.quantile(0.1))} and ${fmt(d.quantile(0.9))}`;
    $("s-t").textContent = e.t.toFixed(3);
    $("s-f").textContent = fmt(e.forward, 2);
    $("s-atm").textContent = pct(e.atm, 2);
    $("s-rms").textContent = err.rmse.toFixed(2);
    $("s-worst").textContent = err.worst.toFixed(2);
    smile(e, animate && MOTION);
    density(e, d, animate && MOTION);
    if (animate) document.querySelectorAll("#stats dd").forEach((dd) => { dd.classList.remove("flash"); void dd.offsetWidth; dd.classList.add("flash"); });
  }
  hover($("smile"), (px, py) => $("smile")._fn?.(px, py));
  hover($("dens"), (px, py) => $("dens")._fn?.(px, py));

  /* ------------------------------------------------------------ heatmap */
  const RAMP = ["#F3E9DC", "#E4CFA9", "#CFA46E", "#A86A4B", "#7E3437", "#5B1726", "#3B0B18"].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  function ramp(s) {
    const p = Math.min(1, Math.max(0, s)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(p)), f = p - i;
    return `rgb(${RAMP[i].map((c, j) => Math.round(c + f * (RAMP[i + 1][j] - c))).join(",")})`;
  }
  const M0 = 0.7, M1 = 1.15;
  const heatStats = (() => {
    let lo = 1, hi = 0;
    for (let i = 0; i <= 60; i++) for (let j = 0; j <= 60; j++) {
      const m = M0 + (M1 - M0) * i / 60, t = E[0].t + (E[5].t - E[0].t) * j / 60, s = VM.at(t);
      const v = Math.sqrt(VM.ssvi(Math.log(m), s.theta)[0] / t);
      lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    return { lo, hi };
  })();
  function heat() {
    const svg = $("heat"); clear(svg);
    const [W, H] = size(svg), narrow = W < 620, L = narrow ? 84 : 92, R = 16, T = 14, B = narrow ? 104 : 72;
    const nx = Math.min(110, Math.round((W - L - R) / 7)), ny = 44;
    const t0 = E[0].t, t1 = E[5].t;
    const x = scale(M0, M1, L, W - R), y = scale(t0, t1, T, H - B);
    const cw = (W - L - R) / nx, ch = (H - B - T) / ny;
    const { lo, hi } = heatStats;
    let cells = "";
    for (let j = 0; j < ny; j++) {
      const t = t0 + (t1 - t0) * (j + 0.5) / ny, s = VM.at(t);
      for (let i = 0; i < nx; i++) {
        const m = M0 + (M1 - M0) * (i + 0.5) / nx, v = Math.sqrt(VM.ssvi(Math.log(m), s.theta)[0] / t);
        cells += `<rect x="${(L + i * cw).toFixed(2)}" y="${(T + j * ch).toFixed(2)}" width="${(cw + 0.6).toFixed(2)}" height="${(ch + 0.6).toFixed(2)}" fill="${ramp((v - lo) / (hi - lo))}"/>`;
      }
    }
    const g = el(svg, "g", { "shape-rendering": "crispEdges" }); g.innerHTML = cells;
    E.forEach((e) => {
      el(svg, "line", { x1: L - 6, x2: L, y1: y(e.t), y2: y(e.t), class: "axis" });
      el(svg, "text", { x: L - 10, y: y(e.t) + 5, "text-anchor": "end" }, dateLabel(e.iso, false) + (e === E[0] || e === E[5] ? " \u201927" : ""));
    });
    for (const m of [0.7, 0.8, 0.9, 1.0, 1.1]) {
      el(svg, "line", { x1: x(m), x2: x(m), y1: H - B, y2: H - B + 6, class: "axis" });
      el(svg, "text", { x: x(m), y: H - B + 22, "text-anchor": "middle" }, m === 1 ? "forward" : `${Math.round(m * 100)}%`);
    }
    el(svg, "text", { x: L, y: H - B + 44, "text-anchor": "start" }, "strike as a share of the forward");
    // the colour scale, labelled in place
    const sw = Math.min(220, (W - L - R) * (narrow ? 0.62 : 0.4)), sx = W - R - sw, sy = H - 6;
    for (let i = 0; i < 44; i++) el(svg, "rect", { x: sx + sw * i / 44, y: sy - 10, width: sw / 44 + 0.5, height: 10, fill: ramp(i / 43) });
    el(svg, "text", { x: sx - 8, y: sy, "text-anchor": "end" }, pct(lo, 0));
    el(svg, "text", { x: sx + sw, y: sy - 16, "text-anchor": "end" }, `${pct(hi, 0)} implied vol`);
    svg._fn = (px, py) => {
      if (px < L || px > W - R || py < T || py > H - B) return null;
      const m = M0 + (px - L) / (W - R - L) * (M1 - M0), t = t0 + (py - T) / (H - B - T) * (t1 - t0), s = VM.at(t);
      const v = Math.sqrt(VM.ssvi(Math.log(m), s.theta)[0] / t);
      return {
        x: px, y: py,
        html: `<b>${pct(v, 2)}</b> implied vol<br>strike ${fmt(m * s.forward)}, ${(m * 100).toFixed(1)}% of the forward<br>${yearsToDate(t)}, ${t.toFixed(3)} years`,
        marks: (g) => {
          el(g, "line", { x1: px, x2: px, y1: T, y2: H - B, class: "cross", style: "stroke:#F7F5F1;opacity:.9" });
          el(g, "line", { x1: L, x2: W - R, y1: py, y2: py, class: "cross", style: "stroke:#F7F5F1;opacity:.9" });
          el(g, "circle", { cx: px, cy: py, r: 5, style: "fill:none;stroke:#F7F5F1;stroke-width:2" });
        },
      };
    };
    $("heat-title").textContent = `Implied vol runs from ${pct(lo, 0)} to ${pct(hi, 0)}, highest in the low-strike wing of the first expiry`;
  }

  /* ------------------------------------------------------------ Vogt: butterfly arbitrage */
  function vogt() {
    const svg = $("vogt"); clear(svg);
    const [W, H] = size(svg), L = 52, R = 16, T = 16, B = 44;
    const k0 = 0.2, k1 = 2.0, g0 = -0.05, g1 = 0.25;
    const x = scale(k0, k1, L, W - R), y = scale(g0, g1, H - B, T);
    const pts = [];
    for (let j = 0; j <= 360; j++) { const k = k0 + (k1 - k0) * j / 360; pts.push([k, VM.durrleman(k, VM.rawSvi(k, VM.VOGT))]); }
    const a = 0.6424, b = 1.2569;
    el(svg, "rect", { x: x(a), y: T, width: x(b) - x(a), height: H - B - T, class: "bad" });
    for (const v of [0, 0.1, 0.2]) {
      el(svg, "line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === 0 ? "axis" : "grid" });
      el(svg, "text", { x: L - 8, y: y(v) + 5, "text-anchor": "end" }, minus(v.toFixed(1)));
    }
    const clip = el(el(svg, "defs"), "clipPath", { id: "vclip" });
    el(clip, "rect", { x: L, y: T, width: W - L - R, height: H - B - T });
    el(svg, "path", { d: path(pts.map(([k, g]) => [x(k), y(g)])), class: "model", "clip-path": "url(#vclip)" });
    el(svg, "path", { d: path(pts.filter(([, g]) => g < 0).map(([k, g]) => [x(k), y(g)])), class: "badline" });
    for (const k of [0.5, 1.0, 1.5, 2.0]) el(svg, "text", { x: x(k), y: H - B + 22, "text-anchor": "middle" }, k.toFixed(1));
    el(svg, "text", { x: W - R, y: H - 4, "text-anchor": "end" }, "log-moneyness k");
    el(svg, "text", { x: (x(a) + x(b)) / 2, y: y(0.19), "text-anchor": "middle", class: "l-bad" }, "g below zero:");
    el(svg, "text", { x: (x(a) + x(b)) / 2, y: y(0.19) + 18, "text-anchor": "middle", class: "l-bad" }, "arbitrage");
    el(svg, "circle", { cx: x(0.8793), cy: y(-0.03286), r: 4, style: "fill:var(--signal)" });
    el(svg, "text", { x: x(0.8793) + 10, y: y(-0.03286) + 18, class: "l-bad" }, "g = \u22120.03286 at k = 0.8793");
    el(svg, "text", { x: x(1.5), y: y(0.085), "text-anchor": "middle", class: "l-model" }, "Durrleman's g");
    svg._fn = (px) => {
      if (px < L || px > W - R) return null;
      const k = k0 + (px - L) / (W - R - L) * (k1 - k0), g = VM.durrleman(k, VM.rawSvi(k, VM.VOGT));
      const gy = y(Math.min(g1, Math.max(g0, g)));
      return {
        x: px, y: gy,
        html: `<b>k = ${k.toFixed(3)}</b>, strike ${fmt(4850 * Math.exp(k))}<br>g = <span class="${g < 0 ? "neg" : ""}">${minus(g.toFixed(4))}</span><br>${g < 0 ? "negative density: arbitrage" : "density positive here"}`,
        marks: (gr) => { el(gr, "line", { x1: px, x2: px, y1: T, y2: H - B, class: "cross" }); el(gr, "circle", { cx: px, cy: gy, r: 5, class: g < 0 ? "dot bad" : "dot" }); },
      };
    };
  }

  /* ------------------------------------------------------------ tables and roadmap */
  const ACC = [
    ["Normalized Black price", "mpmath at 60 digits, all four regions of the method", "16 (1 + h² + t²) ε"],
    ["Textbook prices and Greeks", "Hull, Haug", "4 decimal places, as printed"],
    ["Price → vol → price", "the original price", "relative 1e−12"],
    ["Vol from a 60-digit reference price", "mpmath root finding", "relative 1e−13"],
    ["Greeks", "Richardson finite differences", "relative 1e−7 (first order), 1e−5 (second)"],
    ["Implied vol of a 10,000-option chain", "the vols it was priced from", "relative 1e−12, in one call"],
    ["Forward and discount factor", "the values a synthetic chain was priced with", "relative 1e−10"],
    ["Raw SVI fit", "any smile SVI can make, refitted from 25 points", "1e−11 of the largest variance"],
    ["Durrleman's g", "the density from 50-digit second differences of prices", "relative 1e−10"],
    ["Butterfly check", "Gatheral and Jacquier's theorem 4.2, and their example 3.1", "every case"],
    ["SSVI total variance and its slopes", "mpmath at 60 digits", "relative 1e−13"],
    ["SSVI fit", "the surface a chain was priced from", "relative 1e−10 in θ, 1e−8 in curvature"],
    ["SSVI free of arbitrage", "Gatheral and Jacquier's theorems 4.1 and 4.2, checked on a grid", "every case"],
    ["Calendar check", "the crossing points of two smiles, by mpmath root finding", "1e−13 in log-moneyness"],
    ["Density and its distribution", "Breeden and Litzenberger, from 60-digit differences of prices", "relative 1e−12"],
    ["Density of a flat smile", "Black's lognormal", "relative 1e−12"],
  ];
  $("acc").innerHTML = ACC.map(([a, b, c]) => `<tr><td data-l="Checked"><b>${a}</b></td><td data-l="Against">${b}</td><td data-l="Tolerance">${c}</td></tr>`).join("");

  const BENCH = [
    ["Implied vol, 10,000 options", "Vollum", "14.3 ms", true],
    ["", "QuantLib", "20.6 ms"],
    ["", "vollib", "254.0 ms"],
    ["Black-76 price, 10,000 options", "Vollum", "3.3 ms", true],
    ["", "QuantLib", "6.5 ms"],
    ["", "vollib", "28.5 ms"],
    ["SVI fit, one expiry", "Vollum", "177.4 ms", true],
    ["SSVI fit, all six expiries", "Vollum", "10.8 ms", true],
    ["Sample chain to fitted surface", "Vollum", "18.5 ms", true],
  ];
  $("bench").innerHTML = BENCH.map(([task, lib, t, us]) =>
    `<tr class="${us ? "us" : ""}"><td>${task ? `<b>${task}</b><br>` : ""}${lib}</td><td class="r">${t}</td></tr>`).join("");

  const ROAD = [
    ["0.1", "Core", "Prices, Greeks and implied vol; chain cleaning and forwards; SVI per expiry and SSVI across expiries; butterfly and calendar arbitrage checks; risk-neutral density; smile, total variance and density charts; a sample dataset; documentation", "done"],
    ["0.2", "Parameterizations", "Natural and jump-wings SVI, a put–call parity check, third-order Greeks, Polars in every guide", "done"],
    ["0.3", "Models", "SABR implied vol, SVI surfaces between expiries, vega and spread weights in the fits, heatmap and 3D surface charts", "now"],
    ["0.4", "Models, continued", "Extended SSVI, SABR calibration, Cboe and Deribit data loaders", "next"],
    ["0.5", "Dynamics", "Heston calibration, Dupire local volatility, an optional Numba backend, conda-forge", ""],
    ["0.6", "Products", "Variance swaps, a VIX-style index, sticky-strike and sticky-delta scenarios", ""],
    ["1.0", "Stable", "A frozen API, complete docs, a deprecation policy and a paper for the Journal of Open Source Software", ""],
  ];
  const STATUS = { done: "Released", now: "This release", next: "Next", "": "Planned" };
  $("road").innerHTML = ROAD.map(([v, t, what, s]) =>
    `<li class="${s}"><span class="v">${v}</span><span class="t">${t}</span><p>${what}</p><span class="st">${STATUS[s]}</span></li>`).join("");

  /* ------------------------------------------------------------ the section you are in */
  const links = [...document.querySelectorAll('.bar nav a[href^="#"]')];
  const spy = new IntersectionObserver((entries) => {
    for (const en of entries) if (en.isIntersecting) {
      links.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${en.target.id}`));
    }
  }, { rootMargin: "-40% 0px -55% 0px" });
  links.forEach((a) => { const s = document.querySelector(a.getAttribute("href")); if (s && s.tagName === "SECTION") spy.observe(s); });

  /* ------------------------------------------------------------ draw, and redraw on resize */
  hero();
  explore();
  heat();
  vogt();
  hover($("heat"), (px, py) => $("heat")._fn?.(px, py));
  hover($("vogt"), (px, py) => $("vogt")._fn?.(px, py));
  let frame = 0, lastW = 0;
  const redraw = new ResizeObserver(() => {
    const w = document.documentElement.clientWidth;
    if (w === lastW) return;
    lastW = w;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => { explore(); heat(); vogt(); });
  });
  redraw.observe(document.body);
}
