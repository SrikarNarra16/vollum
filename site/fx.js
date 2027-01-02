/* Vollum website: the two WebGL pieces.
 *
 * 1. The cover field: a fragment shader draws the contour lines of the sample
 *    surface's implied volatility over log-moneyness and time, gilt on oxblood,
 *    drifting slowly and brightening under the pointer. The surface is the one the
 *    sample chain was priced from (vollum.data.SAMPLE_SSVI: rho -0.7, eta 1.1,
 *    gamma 0.4, at-the-money vol 0.21 - 0.035 exp(-t / 0.35)).
 * 2. The fitted SSVI surface in 3D, shaded and coloured by implied vol with the
 *    house ramp, with the six fitted expiries drawn on it. Drag to turn it.
 *
 * Both draw one still frame under prefers-reduced-motion, stop when off screen,
 * and leave the page as it was where WebGL is missing.
 */
{
  const still = matchMedia("(prefers-reduced-motion: reduce)");

  function context(canvas) {
    const opts = { antialias: true, premultipliedAlpha: true, alpha: true, powerPreference: "low-power" };
    try { return canvas.getContext("webgl", opts) || canvas.getContext("experimental-webgl", opts); }
    catch { return null; }
  }
  function program(gl, vs, fs) {
    const make = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, make(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  // A CSS colour as [r, g, b] in 0..1, read from an element's computed style.
  const probe = document.createElement("span");
  probe.style.display = "none";
  document.body.appendChild(probe);
  function rgb(cssColor) {
    probe.style.color = cssColor;
    const m = getComputedStyle(probe).color.match(/[\d.]+/g) || [0, 0, 0];
    return m.slice(0, 3).map((v) => +v / 255);
  }
  const onTheme = (fn) => {
    still.addEventListener?.("change", fn);
    matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", fn);
    new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  };

  /* ------------------------------------------------------------ 1. the cover field */
  (function field() {
    const canvas = document.getElementById("field");
    if (!canvas) return;
    const gl = context(canvas);
    if (!gl) { canvas.remove(); return; }
    const VS = "attribute vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }";
    const FS = `
      #ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
      #else
      precision mediump float;
      #endif
      uniform vec2 res; uniform float time; uniform vec2 mouse; uniform float hover;
      uniform vec3 base; uniform vec3 gilt; uniform float left;

      // implied vol of the sample surface at log-moneyness k and time t
      float vol(float k, float t) {
        float atm = 0.21 - 0.035 * exp(-t / 0.35);
        float th = atm * atm * t;
        float phi = 1.1 * pow(th, -0.4) * pow(1.0 + th, -0.6);
        float x = phi * k - 0.7;
        float w = 0.5 * th * (1.0 - 0.7 * phi * k + sqrt(x * x + 0.51));
        return sqrt(w / t);
      }
      vec2 coords(vec2 frag) {
        vec2 uv = frag / res;
        float k = mix(-0.62, 0.34, uv.x);
        float t = mix(1.35, 0.045, uv.y);          // short expiries at the top
        t *= 1.0 + 0.06 * sin(time * 0.11 + uv.x * 2.2);   // a slow swell through time
        return vec2(k, t);
      }
      float lines(vec2 frag, float per, float phase, float width) {
        vec2 a = coords(frag);
        float v = vol(a.x, a.y) * per - phase;
        vec2 b = coords(frag + vec2(1.0, 0.0)), c = coords(frag + vec2(0.0, 1.0));
        float g = length(vec2(vol(b.x, b.y) * per - phase - v, vol(c.x, c.y) * per - phase - v)) + 1e-5;
        float d = abs(fract(v + 0.5) - 0.5) / g;     // distance to the nearest contour, in pixels
        return 1.0 - smoothstep(width * 0.5, width * 0.5 + 1.0, d);
      }
      void main() {
        vec2 frag = gl_FragCoord.xy;
        vec2 uv = frag / res;
        float phase = time * 0.035;
        float minor = lines(frag, 200.0, phase, 0.7);        // every half vol point
        float major = lines(frag, 20.0, phase * 0.1, 1.2);   // every 5 vol points
        float d = distance(frag, mouse) / max(res.x, res.y);
        float glow = hover * exp(-d * d * 60.0);
        float fade = mix(left, 1.0, smoothstep(0.18, 0.72, uv.x)) * (0.55 + 0.45 * smoothstep(0.0, 0.35, uv.y));
        float a = (0.13 * minor + 0.34 * major) * fade + glow * (0.55 * minor + 0.5 * major);
        a += glow * 0.06;
        gl_FragColor = vec4(mix(base, gilt, clamp(a, 0.0, 1.0)), 1.0);
      }`;
    let prog;
    try { prog = program(gl, VS, FS); } catch { canvas.remove(); return; }
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "p");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const U = {};
    for (const n of ["res", "time", "mouse", "hover", "base", "gilt", "left"]) U[n] = gl.getUniformLocation(prog, n);

    const host = canvas.parentElement;
    let mouse = [-9999, -9999], hover = 0, target = 0, visible = true, raf = 0, t0 = performance.now();
    function colours() {
      gl.uniform3fv(U.base, rgb(getComputedStyle(host).backgroundColor));
      gl.uniform3fv(U.gilt, rgb("#E2C48F"));
      gl.uniform1f(U.left, innerWidth < 900 ? 0.35 : 0.22);
    }
    function resize() {
      const dpr = Math.min(devicePixelRatio || 1, 1.5);
      const w = Math.max(1, Math.round(host.clientWidth * dpr)), h = Math.max(1, Math.round(host.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.uniform2f(U.res, w, h);
      colours();
      frame(performance.now(), true);
    }
    function frame(now, once) {
      hover += (target - hover) * 0.08;
      gl.uniform1f(U.time, still.matches ? 24.0 : (now - t0) / 1000);
      gl.uniform2f(U.mouse, mouse[0], mouse[1]);
      gl.uniform1f(U.hover, still.matches ? 0 : hover);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!once) loop();
    }
    function loop() {
      cancelAnimationFrame(raf);
      if (visible && !still.matches && !document.hidden) raf = requestAnimationFrame((n) => frame(n, false));
    }
    host.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect(), dpr = canvas.width / r.width;
      mouse = [(e.clientX - r.left) * dpr, (r.bottom - e.clientY) * dpr];
      target = 1;
    });
    host.addEventListener("pointerleave", () => { target = 0; });
    const seen = new IntersectionObserver(([en]) => { visible = en.isIntersecting; loop(); });
    seen.observe(host);
    document.addEventListener("visibilitychange", loop);
    const sizer = new ResizeObserver(resize);
    sizer.observe(host);
    onTheme(() => { colours(); frame(performance.now(), true); loop(); });
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); cancelAnimationFrame(raf); canvas.remove(); });
    host.classList.add("gl");
    resize();
    loop();
  })();

  /* ------------------------------------------------------------ 2. the surface in 3D */
  (function surface() {
    const canvas = document.getElementById("surf");
    if (!canvas || typeof VM === "undefined") return;
    const fig = canvas.closest("figure");
    const gl = context(canvas);
    if (!gl) { fig.hidden = true; return; }
    const VS = `
      attribute vec3 pos; attribute vec3 nrm; attribute vec3 col;
      uniform mat4 mvp; uniform mat4 rot;
      varying vec3 vCol; varying vec3 vN; varying float vH;
      void main() {
        vCol = col; vN = (rot * vec4(nrm, 0.0)).xyz; vH = pos.y;
        gl_Position = mvp * vec4(pos, 1.0);
      }`;
    const FS = `
      precision mediump float;
      varying vec3 vCol; varying vec3 vN; varying float vH;
      uniform vec3 light; uniform float unlit;
      void main() {
        if (unlit > 0.5) { gl_FragColor = vec4(vCol, 1.0); return; }
        vec3 n = normalize(vN);
        float diff = abs(dot(n, normalize(light)));
        gl_FragColor = vec4(vCol * (0.55 + 0.5 * diff), 1.0);
      }`;
    let prog;
    try { prog = program(gl, VS, FS); } catch { fig.hidden = true; return; }
    gl.useProgram(prog);

    // the mesh: strike as a share of the forward across, time back, implied vol up
    const E = VM.EXPIRIES, NX = 72, NT = 48, M0 = 0.7, M1 = 1.15, t0 = E[0].t, t1 = E[5].t;
    const RAMP = ["#F3E9DC", "#E4CFA9", "#CFA46E", "#A86A4B", "#7E3437", "#5B1726", "#3B0B18"]
      .map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255));
    const ramp = (s) => {
      const p = Math.min(1, Math.max(0, s)) * 6, i = Math.min(5, Math.floor(p)), f = p - i;
      return RAMP[i].map((c, j) => c + f * (RAMP[i + 1][j] - c));
    };
    const volAt = (m, t) => Math.sqrt(VM.ssvi(Math.log(m), VM.at(t).theta)[0] / t);
    let lo = 1, hi = 0;
    const grid = [];
    for (let j = 0; j < NT; j++) for (let i = 0; i < NX; i++) {
      const m = M0 + (M1 - M0) * i / (NX - 1), t = t0 + (t1 - t0) * j / (NT - 1), v = volAt(m, t);
      grid.push(v); lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    const X = (i) => -1 + 2 * i / (NX - 1), Z = (j) => -0.75 + 1.5 * j / (NT - 1), Y = (v) => -0.35 + 0.9 * (v - lo) / (hi - lo);
    const pos = [], nrm = [], col = [];
    const P = (i, j) => [X(i), Y(grid[j * NX + i]), Z(j)];
    for (let j = 0; j < NT; j++) for (let i = 0; i < NX; i++) {
      const a = P(Math.max(0, i - 1), j), b = P(Math.min(NX - 1, i + 1), j);
      const c = P(i, Math.max(0, j - 1)), d = P(i, Math.min(NT - 1, j + 1));
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [d[0] - c[0], d[1] - c[1], d[2] - c[2]];
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      const l = Math.hypot(...n) || 1;
      pos.push(...P(i, j)); nrm.push(n[0] / l, n[1] / l, n[2] / l);
      col.push(...ramp((grid[j * NX + i] - lo) / (hi - lo)));
    }
    const idx = [];
    for (let j = 0; j < NT - 1; j++) for (let i = 0; i < NX - 1; i++) {
      const a = j * NX + i;
      idx.push(a, a + 1, a + NX, a + 1, a + NX + 1, a + NX);
    }
    // the six fitted expiries, drawn just above the surface
    const lineStart = pos.length / 3;
    E.forEach((e) => {
      const z = -0.75 + 1.5 * (e.t - t0) / (t1 - t0);
      for (let i = 0; i < NX; i++) {
        const m = M0 + (M1 - M0) * i / (NX - 1), y = Y(Math.sqrt(VM.ssvi(Math.log(m), e.theta)[0] / e.t)) + 0.006;
        pos.push(X(i), y, z); nrm.push(0, 1, 0); col.push(0, 0, 0);
      }
    });
    const lineIdx = [];
    for (let s = 0; s < E.length; s++) for (let i = 0; i < NX - 1; i++) {
      const a = lineStart + s * NX + i;
      lineIdx.push(a, a + 1);
    }
    const colBuf = gl.createBuffer();
    const attr = (name, data, buffer = gl.createBuffer()) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const l = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 0, 0);
    };
    attr("pos", pos); attr("nrm", nrm);
    function lineColour() {
      const c = rgb(getComputedStyle(fig).getPropertyValue("--ink").trim() || "#16131A");
      for (let v = lineStart; v < pos.length / 3; v++) col.splice(v * 3, 3, ...c);
      attr("col", col, colBuf);
    }
    lineColour();
    const ext = gl.getExtension("OES_element_index_uint");
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    const all = idx.concat(lineIdx);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ext ? new Uint32Array(all) : new Uint16Array(all), gl.STATIC_DRAW);
    const itype = ext ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, isize = ext ? 4 : 2;
    const U = {};
    for (const n of ["mvp", "rot", "light", "unlit"]) U[n] = gl.getUniformLocation(prog, n);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 0);

    // small matrix helpers, column-major
    const mul = (a, b) => {
      const o = new Float32Array(16);
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
        o[c * 4 + r] = s;
      }
      return o;
    };
    const rx = (a) => { const c = Math.cos(a), s = Math.sin(a); return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]); };
    const ry = (a) => { const c = Math.cos(a), s = Math.sin(a); return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]); };
    const persp = (f, asp, n, far) => {
      const t = 1 / Math.tan(f / 2);
      return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + n) / (n - far), -1, 0, 0, 2 * far * n / (n - far), 0]);
    };
    const move = (z) => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -0.05, z, 1]);

    let yaw = -0.55, pitch = 0.5, spin = 0.0016, dragging = false, last = null, raf = 0, visible = false, idle = 0;
    function draw() {
      const w = canvas.width, h = canvas.height;
      gl.viewport(0, 0, w, h);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const rot = mul(rx(pitch), ry(yaw));
      const mvp = mul(persp(0.62, w / h, 0.1, 20), mul(move(-3.7), rot));
      gl.uniformMatrix4fv(U.mvp, false, mvp);
      gl.uniformMatrix4fv(U.rot, false, rot);
      gl.uniform3f(U.light, 0.4, 1.0, 0.6);
      gl.uniform1f(U.unlit, 0);
      gl.drawElements(gl.TRIANGLES, idx.length, itype, 0);
      gl.uniform1f(U.unlit, 1);
      gl.drawElements(gl.LINES, lineIdx.length, itype, idx.length * isize);
    }
    function tick() {
      if (!dragging && !still.matches && performance.now() > idle) yaw += spin;
      draw();
      loop();
    }
    function loop() {
      cancelAnimationFrame(raf);
      if (visible && !document.hidden && (!still.matches || dragging)) raf = requestAnimationFrame(tick);
    }
    function resize() {
      const dpr = Math.min(devicePixelRatio || 1, 2), r = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.round(r.width * dpr));
      canvas.height = Math.max(1, Math.round(r.height * dpr));
      draw();
    }
    canvas.addEventListener("pointerdown", (e) => { dragging = true; last = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); loop(); });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      yaw += (e.clientX - last[0]) * 0.008;
      pitch = Math.min(1.35, Math.max(0.12, pitch + (e.clientY - last[1]) * 0.006));
      last = [e.clientX, e.clientY];
      if (still.matches) draw();
    });
    const end = () => { dragging = false; idle = performance.now() + 2500; loop(); };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.08], ArrowDown: [0, 0.08] }[e.key];
      if (!step) return;
      e.preventDefault();
      yaw += step[0];
      pitch = Math.min(1.35, Math.max(0.12, pitch + step[1]));
      idle = performance.now() + 4000;
      draw();
    });
    const seen = new IntersectionObserver(([en]) => { visible = en.isIntersecting; loop(); });
    seen.observe(canvas);
    document.addEventListener("visibilitychange", loop);
    const sizer = new ResizeObserver(resize);
    sizer.observe(canvas);
    onTheme(() => { lineColour(); draw(); });
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); cancelAnimationFrame(raf); fig.hidden = true; });
    const lab = document.getElementById("surf-range");
    if (lab) lab.textContent = `${(lo * 100).toFixed(0)}% to ${(hi * 100).toFixed(0)}%`;
    resize();
  })();
}
