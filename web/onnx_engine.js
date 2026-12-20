/* ONNX Runtime Web engine for kinetoorf UNet / Hybrid in-browser annotation.
 *
 * Uses WebGPU when available (falling back to WASM), caches the 30 MB ONNX model
 * in the browser Cache API, and implements exact RC-equivariant tiled inference
 * matching kinetoorf.neural.predict.predict_contig_logits.
 */

(function (global) {
  const WINDOW = 16384;
  const MARGIN = 2048;
  const CORE = WINDOW - 2 * MARGIN; // 12288
  const CACHE_NAME = "kinetoorf-onnx-v1";
  const DEFAULT_ONNX_URL =
    "https://github.com/zephyris/kinetoorf/releases/download/v1.0.0/kinetoorf_unet_v1.onnx";

  let session = null;
  let activeBackend = null;
  let loadedSourceKey = null;

  function u8ToOneHotFwd(u8, start, len) {
    const out = new Float32Array(4 * len);
    for (let i = 0; i < len; i++) {
      const b = u8[start + i];
      if (b < 4) out[b * len + i] = 1.0;
    }
    return out;
  }

  function u8ToOneHotRC(u8, start, len) {
    const out = new Float32Array(4 * len);
    for (let i = 0; i < len; i++) {
      const b = u8[start + len - 1 - i];
      if (b < 4) out[(3 - b) * len + i] = 1.0;
    }
    return out;
  }

  async function fetchModelBytes(url, onLog) {
    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(url);
        if (hit) {
          onLog(`Loaded UNet ONNX model from browser cache (${url}).`);
          return await hit.arrayBuffer();
        }
        onLog(`Downloading UNet ONNX model (~30 MB) from ${url}...`);
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
        await cache.put(url, resp.clone());
        return await resp.arrayBuffer();
      } catch (err) {
        onLog(`Cache unavailable (${err.message}); fetching directly...`);
      }
    }
    onLog(`Downloading UNet ONNX model (~30 MB) from ${url}...`);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    return await resp.arrayBuffer();
  }

  async function ensureSession({ url, file, onLog }) {
    const key = file ? `file:${file.name}:${file.size}:${file.lastModified}` : `url:${url || DEFAULT_ONNX_URL}`;
    if (session && loadedSourceKey === key) {
      return { session, backend: activeBackend };
    }

    if (typeof ort === "undefined") {
      throw new Error("onnxruntime-web failed to load.");
    }
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

    const hasWebGpu = typeof navigator !== "undefined" && !!navigator.gpu;
    const providers = hasWebGpu ? ["webgpu", "wasm"] : ["wasm"];
    onLog(`Initializing ONNX Runtime Web (WebGPU available: ${hasWebGpu})...`);

    const buf = file ? await file.arrayBuffer() : await fetchModelBytes(url || DEFAULT_ONNX_URL, onLog);
    const t0 = performance.now();
    session = await ort.InferenceSession.create(buf, { executionProviders: providers });
    activeBackend = providers[0];
    loadedSourceKey = key;
    onLog(`UNet ONNX session ready on ${activeBackend.toUpperCase()} in ${((performance.now() - t0) / 1000).toFixed(2)}s.`);
    return { session, backend: activeBackend };
  }

  function countTilesForContig(L) {
    const padRight = L + 2 * MARGIN < WINDOW ? WINDOW - L - MARGIN : MARGIN;
    const padLen = MARGIN + L + padRight;
    let n = 0;
    let pos = 0;
    while (pos < L) {
      n++;
      if (pos + CORE >= L) break;
      pos += CORE;
    }
    return { n, padRight, padLen };
  }

  async function runSingleTileRC(u8, ws, useRcTta = true) {
    const xFwd = new ort.Tensor("float32", u8ToOneHotFwd(u8, ws, WINDOW), [1, 4, WINDOW]);
    const outFwd = await session.run({ dna: xFwd });
    const segF = outFwd.seg.data;
    const evF = outFwd.ev.data;
    const distF = outFwd.dist.data;

    if (!useRcTta) {
      return { seg: segF, ev: evF, dist: distF };
    }

    const xRc = new ort.Tensor("float32", u8ToOneHotRC(u8, ws, WINDOW), [1, 4, WINDOW]);
    const outRc = await session.run({ dna: xRc });
    const segR = outRc.seg.data;
    const evR = outRc.ev.data;
    const distR = outRc.dist.data;

    const seg = new Float32Array(2 * 6 * WINDOW);
    for (let s = 0; s < 2; s++) {
      const rs = 1 - s;
      for (let c = 0; c < 6; c++) {
        const offF = (s * 6 + c) * WINDOW;
        const offR = (rs * 6 + c) * WINDOW;
        for (let i = 0; i < WINDOW; i++) {
          seg[offF + i] = 0.5 * (segF[offF + i] + segR[offR + WINDOW - 1 - i]);
        }
      }
    }
    const ev = new Float32Array(2 * 4 * WINDOW);
    for (let s = 0; s < 2; s++) {
      const rs = 1 - s;
      for (let c = 0; c < 4; c++) {
        const offF = (s * 4 + c) * WINDOW;
        const offR = (rs * 4 + c) * WINDOW;
        for (let i = 0; i < WINDOW; i++) {
          ev[offF + i] = 0.5 * (evF[offF + i] + evR[offR + WINDOW - 1 - i]);
        }
      }
    }
    const dist = new Float32Array(2 * 2 * WINDOW);
    for (let s = 0; s < 2; s++) {
      const rs = 1 - s;
      for (let c = 0; c < 2; c++) {
        const offF = (s * 2 + c) * WINDOW;
        const offR = (rs * 2 + c) * WINDOW;
        for (let i = 0; i < WINDOW; i++) {
          dist[offF + i] = 0.5 * (distF[offF + i] + distR[offR + WINDOW - 1 - i]);
        }
      }
    }
    return { seg, ev, dist };
  }

  async function predictContigLogits(arrP, { useRcTta = true, onTile, isCancelled } = {}) {
    const L = arrP.length;
    const { padRight, padLen } = countTilesForContig(L);
    const padded = new Uint8Array(padLen);
    padded.fill(4);
    padded.set(arrP, MARGIN);

    const starts = [];
    let pos = 0;
    while (pos < L) {
      starts.push(Math.min(pos, padLen - WINDOW));
      if (pos + CORE >= L) break;
      pos += CORE;
    }

    const segOut = new Float32Array(2 * 6 * L);
    const evOut = new Float32Array(2 * 4 * L);
    const counts = new Float32Array(L);

    for (let ti = 0; ti < starts.length; ti++) {
      if (isCancelled && isCancelled()) {
        throw new Error("CANCELLED");
      }
      const ws = starts[ti];
      const { seg, ev } = await runSingleTileRC(padded, ws, useRcTta);

      const cLo = Math.max(0, ws);
      const cHi = Math.min(L, ws + CORE);
      const wLo = cLo - ws + MARGIN;
      for (let s = 0; s < 2; s++) {
        for (let c = 0; c < 6; c++) {
          const dstOff = (s * 6 + c) * L + cLo;
          const srcOff = (s * 6 + c) * WINDOW + wLo;
          for (let i = 0; i < cHi - cLo; i++) {
            segOut[dstOff + i] += seg[srcOff + i];
          }
        }
        for (let c = 0; c < 4; c++) {
          const dstOff = (s * 4 + c) * L + cLo;
          const srcOff = (s * 4 + c) * WINDOW + wLo;
          for (let i = 0; i < cHi - cLo; i++) {
            evOut[dstOff + i] += ev[srcOff + i];
          }
        }
      }
      for (let i = cLo; i < cHi; i++) counts[i] += 1.0;

      if (onTile) onTile(ti + 1, starts.length);
      // Yield so UI & Cancel button stay responsive even on WASM fallback
      if (activeBackend === "wasm") {
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    for (let i = 0; i < L; i++) {
      if (counts[i] > 1.0) {
        const inv = 1.0 / counts[i];
        for (let k = 0; k < 12; k++) segOut[k * L + i] *= inv;
        for (let k = 0; k < 8; k++) evOut[k * L + i] *= inv;
      }
    }
    return { segOut, evOut };
  }

  function softmax1d(arr) {
    let m = -Infinity;
    for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    const ex = new Float32Array(arr.length);
    let sum = 0;
    for (let i = 0; i < arr.length; i++) {
      const v = Math.exp(arr[i] - m);
      ex[i] = v;
      sum += v;
    }
    for (let i = 0; i < arr.length; i++) ex[i] /= sum || 1;
    return ex;
  }

  function drawLocusPanels(locus, { seg, ev, dist }, { geneCanvas, slasCanvas, startCanvas }) {
    const si = locus.strand === "+" ? 0 : 1;
    const { lo, hi, w_lo: wLo, enc_len: encLen, start, end, prev_end: prevEnd, next_start: nextStart } = locus;

    const plotFrame = (canvas, yLabel, title) => {
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      const padL = 52, padR = 16, padT = 24, padB = 28;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, padT);
      ctx.lineTo(padL, H - padB);
      ctx.lineTo(W - padR, H - padB);
      ctx.stroke();
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      ctx.fillText(title, padL + 4, 15);
      ctx.save();
      ctx.translate(14, (padT + H - padB) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = "#475569";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
      return { ctx, W, H, padL, padR, padT, padB };
    };

    const sx = (pos, f) => f.padL + ((pos - lo) / Math.max(hi - lo, 1)) * (f.W - f.padL - f.padR);
    const sy = (val, f, yMin = -0.04, yMax = 1.06) =>
      f.H - f.padB - ((val - yMin) / (yMax - yMin)) * (f.H - f.padT - f.padB);

    // Panel 1: P(CDS) + predicted CDS + candidate starts
    const gpStr = locus.gp !== null ? locus.gp.toFixed(3) : "n/a";
    const spStr = locus.sp !== null ? locus.sp.toFixed(3) : "n/a";
    const f1 = plotFrame(
      geneCanvas,
      "P(CDS)",
      `${locus.id} | ${locus.chrom}:${(start + 1).toLocaleString()}-${end.toLocaleString()} (${locus.strand}) | P(gene)=${gpStr}, P(start)=${spStr}`
    );
    f1.ctx.fillStyle = "rgba(5, 112, 176, 0.16)";
    const cx0 = sx(Math.max(lo, start), f1), cx1 = sx(Math.min(hi, end), f1);
    f1.ctx.fillRect(cx0, f1.padT, Math.max(1, cx1 - cx0), f1.H - f1.padT - f1.padB);

    const sLo = Math.max(0, lo - wLo);
    const sHi = Math.min(encLen, hi - wLo);
    f1.ctx.strokeStyle = "#0570b0";
    f1.ctx.lineWidth = 1.8;
    f1.ctx.beginPath();
    let started = false;
    for (let i = sLo; i < sHi; i++) {
      let mx = -Infinity;
      for (let c = 0; c < 6; c++) {
        const v = seg[(si * 6 + c) * WINDOW + i];
        if (v > mx) mx = v;
      }
      let denom = 0, cdsSum = 0;
      for (let c = 0; c < 6; c++) {
        const e = Math.exp(seg[(si * 6 + c) * WINDOW + i] - mx);
        denom += e;
        if (c >= 2 && c <= 4) cdsSum += e;
      }
      const pCds = cdsSum / (denom || 1);
      const px = sx(wLo + i, f1), py = sy(pCds, f1);
      if (!started) { f1.ctx.moveTo(px, py); started = true; } else f1.ctx.lineTo(px, py);
    }
    f1.ctx.stroke();

    const chosenStart = locus.strand === "+" ? start : end - 1;
    for (const alt of locus.alts.slice(0, 6)) {
      const ax = sx(alt.pos, f1);
      f1.ctx.strokeStyle = alt.pos === chosenStart ? "#b2182b" : "#94a3b8";
      f1.ctx.lineWidth = alt.pos === chosenStart ? 1.8 : 1.1;
      f1.ctx.setLineDash([4, 3]);
      f1.ctx.beginPath();
      f1.ctx.moveTo(ax, f1.padT);
      f1.ctx.lineTo(ax, f1.H - f1.padB);
      f1.ctx.stroke();
    }
    f1.ctx.setLineDash([]);
    f1.ctx.fillStyle = "#475569";
    f1.ctx.font = "10px sans-serif";
    f1.ctx.fillText(lo.toLocaleString(), f1.padL, f1.H - 8);
    f1.ctx.textAlign = "right";
    f1.ctx.fillText(hi.toLocaleString() + " bp", f1.W - f1.padR, f1.H - 8);

    // Panel 2: SLAS & PAS cumulative distributions clipped to same-strand intergenic zone
    const f2 = plotFrame(
      slasCanvas,
      "SLAS / PAS",
      "Upstream SLAS (orange) & Downstream PAS (green) 5'→3' CDFs + Per-Base P(SLAS)"
    );
    const wHi = wLo + encLen;
    let z0, z1, p0, p1;
    if (locus.strand === "+") {
      z0 = Math.max(wLo, prevEnd, start - 1500);
      z1 = Math.max(z0, Math.min(wHi, start));
      p0 = Math.max(wLo, Math.min(wHi, end));
      p1 = Math.max(p0, Math.min(wHi, nextStart, end + 1500));
    } else {
      z0 = Math.max(wLo, Math.min(wHi, end));
      z1 = Math.max(z0, Math.min(wHi, nextStart, end + 1500));
      p0 = Math.max(wLo, prevEnd, start - 1500);
      p1 = Math.max(p0, Math.min(wHi, start));
    }

    const drawCdf = (a, b, ch, color) => {
      if (b - a <= 10) return;
      const raw = new Float32Array(b - a);
      const off = (si * 2 + ch) * WINDOW;
      for (let i = 0; i < b - a; i++) raw[i] = dist[off + (a - wLo) + i];
      const probs = softmax1d(raw);
      const cdf = new Float32Array(b - a);
      if (locus.strand === "+") {
        let acc = 0;
        for (let i = 0; i < probs.length; i++) { acc += probs[i]; cdf[i] = acc; }
      } else {
        let acc = 0;
        for (let i = probs.length - 1; i >= 0; i--) { acc += probs[i]; cdf[i] = acc; }
      }
      f2.ctx.strokeStyle = color;
      f2.ctx.lineWidth = 2.2;
      f2.ctx.beginPath();
      for (let i = 0; i < cdf.length; i++) {
        const px = sx(a + i, f2), py = sy(cdf[i], f2);
        if (i === 0) f2.ctx.moveTo(px, py); else f2.ctx.lineTo(px, py);
      }
      f2.ctx.stroke();
    };
    drawCdf(z0, z1, 0, "#e66101");
    drawCdf(p0, p1, 1, "#1b7837");

    // Per-base P(SLAS)
    f2.ctx.strokeStyle = "rgba(84, 39, 143, 0.55)";
    f2.ctx.lineWidth = 1.1;
    f2.ctx.beginPath();
    const slasEvOff = (si * 4 + 2) * WINDOW;
    for (let i = sLo; i < sHi; i++) {
      const z = Math.max(-20, Math.min(20, ev[slasEvOff + i]));
      const ps = 1.0 / (1.0 + Math.exp(-z));
      const px = sx(wLo + i, f2), py = sy(ps, f2);
      if (i === sLo) f2.ctx.moveTo(px, py); else f2.ctx.lineTo(px, py);
    }
    f2.ctx.stroke();

    // Optional experimental slapquant SLAS CDF
    if (locus.sq_slas && locus.sq_slas.length > 0 && z1 > z0) {
      const u = new Float32Array(z1 - z0);
      let uSum = 0;
      for (const [pos, use] of locus.sq_slas) {
        if (pos >= z0 && pos < z1) { u[pos - z0] += use; uSum += use; }
      }
      if (uSum > 0) {
        f2.ctx.strokeStyle = "#111827";
        f2.ctx.lineWidth = 1.9;
        f2.ctx.setLineDash([5, 3]);
        f2.ctx.beginPath();
        let acc = 0;
        if (locus.strand === "+") {
          for (let i = 0; i < u.length; i++) {
            acc += u[i] / uSum;
            const px = sx(z0 + i, f2), py = sy(acc, f2);
            if (i === 0) f2.ctx.moveTo(px, py); else f2.ctx.lineTo(px, py);
          }
        } else {
          for (let i = u.length - 1; i >= 0; i--) {
            acc += u[i] / uSum;
            const px = sx(z0 + i, f2), py = sy(acc, f2);
            if (i === u.length - 1) f2.ctx.moveTo(px, py); else f2.ctx.lineTo(px, py);
          }
        }
        f2.ctx.stroke();
        f2.ctx.setLineDash([]);
      }
    }
    f2.ctx.fillStyle = "#475569";
    f2.ctx.font = "10px sans-serif";
    f2.ctx.textAlign = "left";
    f2.ctx.fillText(lo.toLocaleString(), f2.padL, f2.H - 8);
    f2.ctx.textAlign = "right";
    f2.ctx.fillText(hi.toLocaleString() + " bp", f2.W - f2.padR, f2.H - 8);

    // Panel 3: Start-codon calibrated posterior bars + 5'->3' CDF on the SAME genomic coordinates [lo, hi]
    const alts = locus.alts || [];
    const f3 = plotFrame(
      startCanvas,
      "Prob / CDF",
      `Calibrated Start-Codon Distribution (${alts.length || 1} candidate in-frame ATG${alts.length === 1 ? "" : "s"}, genomic coords)`
    );
    if (alts.length === 0) {
      f3.ctx.fillStyle = "#475569";
      f3.ctx.font = "12px sans-serif";
      f3.ctx.textAlign = "center";
      f3.ctx.fillText("Single unambiguous start codon (P = 1.000)", f3.W / 2, f3.H / 2);
    } else {
      const by0 = sy(0, f3);
      f3.ctx.fillStyle = "rgba(116, 169, 207, 0.78)";
      for (let i = 0; i < alts.length; i++) {
        if (alts[i].pos < lo || alts[i].pos > hi) continue;
        const bx = sx(alts[i].pos, f3);
        const by = sy(alts[i].prob, f3);
        f3.ctx.fillRect(bx - 3, by, 6, by0 - by);
      }

      // Draw CDF in 5'->3' transcript order along genomic x-axis [lo, hi]
      const ordered = [...alts].sort((a, b) => (locus.strand === "+" ? a.pos - b.pos : b.pos - a.pos));
      f3.ctx.strokeStyle = "#b2182b";
      f3.ctx.lineWidth = 2.2;
      f3.ctx.beginPath();
      const xStart = locus.strand === "+" ? f3.padL : f3.W - f3.padR;
      const xEnd = locus.strand === "+" ? f3.W - f3.padR : f3.padL;
      f3.ctx.moveTo(xStart, sy(0, f3));
      let prevCdf = 0;
      for (let i = 0; i < ordered.length; i++) {
        const clampedPos = Math.max(lo, Math.min(hi, ordered[i].pos));
        const x = sx(clampedPos, f3);
        f3.ctx.lineTo(x, sy(prevCdf, f3));
        f3.ctx.lineTo(x, sy(ordered[i].cdf, f3));
        prevCdf = ordered[i].cdf;
      }
      f3.ctx.lineTo(xEnd, sy(1.0, f3));
      f3.ctx.stroke();

      // Highlight chosen start codon position for easy vertical alignment with Panel 1
      const cxChosen = sx(chosenStart, f3);
      f3.ctx.strokeStyle = "rgba(178, 24, 43, 0.45)";
      f3.ctx.lineWidth = 1.2;
      f3.ctx.setLineDash([4, 3]);
      f3.ctx.beginPath();
      f3.ctx.moveTo(cxChosen, f3.padT);
      f3.ctx.lineTo(cxChosen, f3.H - f3.padB);
      f3.ctx.stroke();
      f3.ctx.setLineDash([]);
    }
    f3.ctx.fillStyle = "#475569";
    f3.ctx.font = "10px sans-serif";
    f3.ctx.textAlign = "left";
    f3.ctx.fillText(lo.toLocaleString(), f3.padL, f3.H - 8);
    f3.ctx.textAlign = "right";
    f3.ctx.fillText(hi.toLocaleString() + " bp", f3.W - f3.padR, f3.H - 8);
  }

  global.KinetoOnnx = {
    WINDOW,
    DEFAULT_ONNX_URL,
    ensureSession,
    countTilesForContig,
    predictContigLogits,
    runSingleTileRC,
    drawLocusPanels,
  };
})(window);
