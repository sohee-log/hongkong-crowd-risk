"use strict";

const $ = (id) => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const fieldInfo = [
  ["n_total", "총 인원 수", "명", 0],
  ["density_m2", "면적당 밀도", "명/㎡", 2],
  ["local_max_density_m2", "국부 최대 밀도", "명/㎡", 1],
  ["density_change_m2_s", "밀도 변화율", "명/㎡·s", 3],
  ["mean_speed_mps", "평균 보행 속도", "m/s", 2],
  ["high_density_duration_s", "고밀도 지속", "초", 0],
  ["direction", "이동 방향", "상·하·가로", 0],
  ["nearest_distance_p10_m", "군중 간 거리", "m", 2],
  ["speed_std_mps", "속도 편차", "m/s", 2],
];
const signalNames = {
  crowded: "전체·국부 밀집", severe_local_crowding: "심한 국부 밀집",
  density_rising: "밀도 증가", slow_flow: "속도 저하", close_spacing: "가까운 사람 간 거리",
  high_density_persists: "밀집 지속", opposing_flow: "역방향 이동",
  speed_dispersion: "속도 편차 증가", bottleneck: "병목 구역", slope_present: "경사 구역",
};
const gradeText = {
  0: ["0 · 낮음", "밀도 기준 미만"],
  1: ["1 · 관찰", "3명/㎡ 이상, 또는 2명/㎡ 이상에서 신호 겹침"],
  2: ["2 · 주의", "4명/㎡ 이상, 또는 3명/㎡ 이상에서 신호 겹침"],
  3: ["3 · 높음", "5명/㎡ 이상, 또는 4명/㎡ 이상에서 신호 겹침"],
};
const state = { data: null, byZone: {}, offset: 0, zone: "B_NARROW", metric: "density_m2", timer: null };

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text !== null) node.textContent = text;
  return node;
}
function fmt(value, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(digits);
}
function frame() { return state.data.frames[state.offset]; }
function windowAt(zone, time) {
  const rows = state.byZone[zone] || [];
  for (let i = rows.length - 1; i >= 0; i--) if (rows[i].time <= time) return rows[i];
  return null;
}
function metricValue(row, key) {
  if (!row) return null;
  if (key === "direction") {
    const up = row.values.direction_up_share, down = row.values.direction_down_share;
    return up === null || down === null ? null : Math.min(up, down);
  }
  return row.values[key];
}
function gradeClass(grade) { return grade === null || grade === undefined ? "null" : String(grade); }
function renderOverview(current) {
  const cards = $("overview-zones");
  cards.replaceChildren();
  for (const zone of state.data.zones) {
    const w = windowAt(zone.id, current.time);
    const counts = state.data.health.grade_counts_by_zone[zone.id];
    const button = document.createElement("button");
    button.className = `overview-card${zone.id === state.zone ? " active" : ""}`;
    const title = document.createElement("div");
    title.className = "overview-title";
    const name = document.createElement("span"); name.textContent = zone.name;
    const grade = document.createElement("span");
    grade.className = `overview-grade grade-${w ? gradeClass(w.grade) : "null"}`;
    grade.textContent = w ? (w.grade === null ? "데이터 없음" : gradeText[w.grade][0]) : "대기 중";
    title.append(name, grade);
    const detail = document.createElement("div");
    detail.className = "overview-detail";
    detail.textContent = `주의 이상 ${counts[2] + counts[3]}회 · 데이터 없음 ${counts.null}/78 · 밀도 ${w ? fmt(w.values.density_m2, 2) : "—"}명/㎡`;
    button.append(title, detail);
    button.addEventListener("click", () => { state.zone = zone.id; render(); });
    cards.append(button);
  }
  const svg = $("grade-heatmap");
  svg.replaceChildren();
  const x0 = 88, cellW = 12.5, rowY = [8, 37, 66], rowH = 22;
  const refCells = (state.data.reference_end_s - 10) / 5 + 1;
  svg.append(svgEl("rect", { x: x0, y: 3, width: refCells * cellW, height: 89,
    fill: "#f0f5fa" }));
  const color = { 0: "#d8f1ed", 1: "#bfece5", 2: "#fbdca6", 3: "#f6b7c5", null: "#e3eaf1" };
  state.data.zones.forEach((zone, zi) => {
    svg.append(svgEl("text", { x: 5, y: rowY[zi] + 16, class: "heatmap-label" }, zone.name));
    (state.byZone[zone.id] || []).forEach((w, i) => {
      const rect = svgEl("rect", { x: x0 + i * cellW, y: rowY[zi], width: cellW, height: rowH,
        rx: 2, fill: color[w.grade === null ? "null" : w.grade], class: "heatmap-cell" });
      rect.append(svgEl("title", {}, `${zone.name} · ${w.time}초 · ${w.grade === null ? "데이터 없음" : gradeText[w.grade][0]}`));
      rect.addEventListener("click", () => { stop(); state.zone = zone.id; setFrame(Math.round(w.time)); });
      svg.append(rect);
    });
  });
  const refX = x0 + refCells * cellW;
  svg.append(svgEl("line", { x1: refX, x2: refX, y1: 0, y2: 92,
    stroke: "#8aa49e", "stroke-width": 1.5, "stroke-dasharray": "5 3" }));
  const cursorX = x0 + Math.max(0, Math.min(77, (current.time - 10) / 5)) * cellW + cellW / 2;
  svg.append(svgEl("line", { x1: cursorX, x2: cursorX, y1: 1, y2: 91,
    stroke: "#25464d", "stroke-width": 2 }));
  for (const t of [10, 100, 200, 300, 395]) svg.append(svgEl("text", {
    x: x0 + ((t - 10) / 5) * cellW, y: 113, class: "heatmap-axis" }, `${t}초`));
}
function nextEvent() {
  const events = state.data.windows.filter(w => w.grade !== null && w.grade >= 2)
    .sort((a, b) => a.time - b.time || a.zone.localeCompare(b.zone));
  const next = events.find(w => w.time > frame().time) || events[0];
  if (next) { stop(); state.zone = next.zone; setFrame(Math.round(next.time)); }
}
function stop() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "재생");
}
function start() {
  if (state.offset >= state.data.frames.length - 1) state.offset = 0;
  const speed = Number($("speed").value);
  stop();
  state.timer = setInterval(() => {
    if (state.offset >= state.data.frames.length - 1) { stop(); return; }
    setFrame(state.offset + 1);
  }, Math.round(900 / speed));
  $("play").textContent = "Ⅱ";
  $("play").setAttribute("aria-label", "일시정지");
}
function setFrame(offset) {
  state.offset = Math.max(0, Math.min(state.data.frames.length - 1, offset));
  render();
}
function renderPhoto(current) {
  const name = state.data.frame_url_prefix.includes("seq_") ? String(current.index).padStart(6, "0") : String(current.index);
  $("frame-image").src = `${state.data.frame_url_prefix}${name}${state.data.frame_url_suffix}`;
  $("frame-image").alt = `Mall Frame ${current.index}`;
  $("detected").textContent = `${current.tracks.length}명 검출`;
  const overlay = $("box-overlay");
  overlay.replaceChildren();
  const selectedBand = state.data.photo_zones[state.zone];
  overlay.append(svgEl("rect", { x: 0, y: selectedBand.top, width: 640,
    height: selectedBand.bottom - selectedBand.top, class: "photo-zone-band" }));
  for (const zone of state.data.zones) {
    const band = state.data.photo_zones[zone.id];
    overlay.append(svgEl("line", { x1: 0, x2: 640, y1: band.top, y2: band.top,
      class: "photo-zone-line" }));
    overlay.append(svgEl("text", { x: 10, y: Math.max(18, band.top + 21),
      class: "photo-zone-label" }, zone.name));
  }
  for (const person of current.tracks) {
    const [x1, y1, x2, y2] = person.box;
    const active = person.zone === state.zone;
    const low = person.score < .25;
    const rect = svgEl("rect", { x: x1, y: y1, width: Math.max(0, x2 - x1), height: Math.max(0, y2 - y1),
      class: `person-box${active ? " active" : ""}${low ? " low" : ""}` });
    rect.append(svgEl("title", {}, `${person.id} · confidence ${fmt(person.score, 2)} · ${person.quality}`));
    overlay.append(rect);
    if (active) overlay.append(svgEl("circle", { cx: person.u, cy: person.v, r: 3.5,
      class: `foot-point${low ? " low" : ""}` }));
  }
}
function renderMap(current) {
  const map = $("alley-map");
  map.replaceChildren();
  const xTo = (x) => 180 + x * 82;
  const yTo = (y) => 454 - y * 35;
  for (const zone of state.data.zones) {
    const [x0, y0, x1, y1] = zone.bounds;
    const active = zone.id === state.zone;
    const w = windowAt(zone.id, current.time);
    const rect = svgEl("rect", { x: xTo(x0), y: yTo(y1), width: xTo(x1) - xTo(x0),
      height: yTo(y0) - yTo(y1), rx: 5,
      class: `map-zone map-grade-${w ? gradeClass(w.grade) : "null"}${active ? " active" : ""}` });
    rect.addEventListener("click", () => { state.zone = zone.id; render(); });
    map.append(rect);
    for (let gx = x0; gx < x1 - 1e-6; gx += 1) for (let gy = y0; gy < y1 - 1e-6; gy += 1) {
      const width = Math.min(1, x1-gx), height = Math.min(1, y1-gy);
      const count = current.tracks.filter(p => p.zone === zone.id && p.x >= gx && p.x < gx+width
        && p.y >= gy && p.y < gy+height).length;
      const density = count / (width * height);
      const fill = density >= 4 ? "#348f86" : density >= 3 ? "#72bcae"
        : density >= 2 ? "#a8d8cd" : density >= 1 ? "#d6ece6" : "#f7fbfa";
      map.append(svgEl("rect", { x: xTo(gx), y: yTo(gy+height),
        width: width*82, height: height*35, fill, class: "map-cell" }));
    }
    map.append(svgEl("rect", { x: xTo(x0), y: yTo(y1), width: xTo(x1)-xTo(x0),
      height: yTo(y0)-yTo(y1), rx: 5, fill: "none", "pointer-events": "none",
      class: `map-zone map-grade-${w ? gradeClass(w.grade) : "null"}${active ? " active" : ""}` }));
    map.append(svgEl("text", { x: xTo(x1) + 10, y: (yTo(y0) + yTo(y1)) / 2 + 4,
      class: `map-label${active ? " active" : ""}` }, zone.name));
    const up = w?.values.direction_up_share, down = w?.values.direction_down_share;
    if (up !== null && up !== undefined && down !== null && down !== undefined) {
      const arrow = up >= down ? "↑" : "↓";
      map.append(svgEl("text", { x: xTo(x0)+7, y: (yTo(y0)+yTo(y1))/2+5,
        class: "map-arrow" }, `${arrow}${fmt(100*Math.max(up, down), 0)}%`));
    }
  }
  map.append(svgEl("text", { x: 20, y: 33, class: "map-axis" }, "출구  y=12m"));
  map.append(svgEl("text", { x: 20, y: 473, class: "map-axis" }, "입구  y=0m"));
  for (const person of current.tracks) {
    if (!person.zone) continue;
    const active = person.zone === state.zone;
    const dot = svgEl("circle", { cx: xTo(person.x), cy: yTo(person.y), r: active ? 4.2 : 2.6,
      class: `map-point${active ? " active" : ""}${person.score < .25 ? " uncertain" : ""}` });
    dot.append(svgEl("title", {}, `${person.id} · ${person.zone}`));
    map.append(dot);
  }
  const counts = Object.fromEntries(state.data.zones.map(z => [z.id, 0]));
  for (const person of current.tracks) if (person.zone) counts[person.zone]++;
  const tabs = $("zone-tabs");
  tabs.replaceChildren();
  for (const zone of state.data.zones) {
    const button = document.createElement("button");
    button.textContent = `${zone.name} · ${counts[zone.id]}명`;
    button.className = zone.id === state.zone ? "active" : "";
    button.setAttribute("aria-pressed", String(zone.id === state.zone));
    button.addEventListener("click", () => { state.zone = zone.id; render(); });
    tabs.append(button);
  }
  const selected = state.data.zones.find(z => z.id === state.zone);
  $("zone-meta").textContent = `폭 ${fmt(selected.width, 1)}m · 경사면 길이 ${fmt(selected.length, 0)}m · 면적 ${fmt(selected.area, 1)}㎡ · 경사 ${fmt(selected.slope, 0)}°  |  모두 가상 설정`;
}
function renderSignal(current) {
  const w = windowAt(state.zone, current.time);
  $("window-time").textContent = w ? `${w.time}초 구간` : "첫 구간: 10초";
  const grade = w?.grade;
  const card = $("grade-card");
  card.className = `grade-card grade-${grade === null || grade === undefined ? "none" : grade}`;
  const label = w ? (grade === null ? ["데이터 없음", "필수 지표 부족"] : gradeText[grade]) : ["계산 대기", "첫 구간 대기 중"];
  $("grade-value").textContent = label[0];
  $("grade-description").textContent = label[1];
  $("quality").textContent = w ? (w.quality === "ok" ? "양호" : "일부 불확실") : "—";
  const ladder = $("rule-ladder");
  ladder.replaceChildren();
  const checks = w?.rule_checks || {};
  const ruleRows = [
    ["grade_1", "1단계 · 주의 밀도", c => `밀집 ${c.crowded ? "✓" : "✗"} · 국부+증가 ${c.local_plus_rising ? "✓" : "✗"}`],
    ["grade_2", "2단계 · 경계 밀도", c => `교란 ${c.disturbance_count}/2 · 병목 ${c.bottleneck ? "✓" : "✗"} · 심한 밀집 ${c.severe ? "✓" : "✗"}`],
    ["grade_3", "3단계 · 위험 밀도", c => `심한 밀집 ${c.severe ? "✓" : "✗"} · 병목 ${c.bottleneck ? "✓" : "✗"} · 지속 ${c.sustained ? "✓" : "✗"} · 추가 ${c.additional_count}/2`],
  ];
  for (const [key, title, detail] of ruleRows) {
    const check = checks[key];
    const row = document.createElement("div");
    row.className = `rule-row${check?.met ? " met" : ""}`;
    const content = document.createElement("div");
    const name = document.createElement("strong"); name.textContent = title;
    const description = document.createElement("div");
    description.className = "rule-detail";
    description.textContent = check ? (check.detail ?? detail(check)) : "필수 지표 부족";
    const tick = document.createElement("span"); tick.className = "rule-check";
    tick.textContent = check ? (check.met ? "✓ 충족" : "✗ 미충족") : "—";
    content.append(name, description); row.append(content, tick); ladder.append(row);
  }
  const signals = $("signals");
  signals.replaceChildren();
  if (w?.signals?.length) {
    for (const code of w.signals) {
      const chip = document.createElement("span");
      chip.className = "signal-chip";
      chip.textContent = signalNames[code] || code;
      signals.append(chip);
    }
  } else {
    const empty = document.createElement("span");
    empty.className = "empty-text";
    empty.textContent = w ? (grade === null ? "데이터 부족" : "감지된 변화 없음") : "계산된 구간 없음";
    signals.append(empty);
  }
  const context = $("context");
  context.replaceChildren();
  for (const code of w?.context || []) {
    const chip = document.createElement("span");
    chip.className = "signal-chip context-chip";
    chip.textContent = signalNames[code] || code;
    context.append(chip);
  }
  if (!context.children.length) {
    const empty = document.createElement("span"); empty.className = "empty-text";
    empty.textContent = w ? "해당 조건 없음" : "계산된 구간 없음";
    context.append(empty);
  }
  const missing = w?.grade_reasons?.find(r => r.startsWith("missing:"));
  $("missing-note").textContent = missing ? `데이터 부족: ${missing.slice(8).replaceAll(",", ", ")}`
    : w?.quality === "partial" ? "이동 추적 불완전 · 속도·방향은 참고용" : "";
}
function renderFeatureComparison(current) {
  const selected = windowAt(state.zone, current.time);
  const container = $("feature-comparison");
  container.replaceChildren();
  const limitsByZone = state.data.reference_limits_by_zone;
  for (const [key, name, unit, digits] of fieldInfo) {
    const limitKey = key === "direction" ? "opposing_flow_share" : key;
    const limits = limitsByZone[state.zone]?.[limitKey];
    const value = metricValue(selected, key);
    const card = document.createElement("div"); card.className = "feature-compare-card";
    const head = document.createElement("div"); head.className = "feature-compare-head";
    const title = document.createElement("span"); title.textContent = name;
    const number = document.createElement("strong");
    if (key === "direction" && selected?.values.direction_up_share !== null && selected?.values.direction_up_share !== undefined) {
      const f = selected.values;
      number.textContent = `${fmt(100*f.direction_up_share,0)} / ${fmt(100*f.direction_down_share,0)} / ${fmt(100*f.direction_cross_share,0)}%`;
    } else number.textContent = value === null || value === undefined ? "—" : `${fmt(value,digits)} ${unit}`;
    head.append(title, number); card.append(head);
    const note = document.createElement("div"); note.className = "feature-compare-note";
    const lowMetric = key === "mean_speed_mps" || key === "nearest_distance_p10_m";
    if (value === null || value === undefined) note.textContent = "현재 구간 데이터 없음";
    else if (!limits) note.textContent = "구역 기준값 부족";
    else note.textContent = key === "direction" && limits.p95 >= .5
      ? `${state.zone.slice(0,1)} 기준 n=${limits.n} · p95=50% 상한, 역방향 신호 제외`
      : `${state.zone.slice(0,1)} 기준 n=${limits.n} · ${value >= limits.p95 ? "p95 이상" : value >= limits.p80 ? "p80 이상" : value <= limits.p20 ? "p20 이하" : "p20~p80"}${lowMetric ? " · 낮을수록 주의" : ""}`;
    card.append(note);
    const bullet = document.createElement("div"); bullet.className = "bullet-track";
    if (limits) {
      const min = Math.min(0, limits.p20, value ?? limits.p20);
      const max = Math.max(1e-6, limits.p95, value ?? limits.p95) * 1.15;
      const pos = (v) => Math.max(0, Math.min(100, 100*(v-min)/(max-min)));
      const range = document.createElement("div"); range.className = "bullet-range";
      range.style.left = `${pos(limits.p20)}%`; range.style.width = `${Math.max(0,pos(limits.p80)-pos(limits.p20))}%`;
      bullet.append(range);
      for (const percentile of ["p20", "p80", "p95"]) {
        const tick = document.createElement("div");
        tick.className = `bullet-tick${percentile === (lowMetric ? "p20" : "p80") ? " high" : ""}`;
        tick.style.left = `${pos(limits[percentile])}%`; tick.title = `${percentile}: ${fmt(limits[percentile],digits)}`;
        bullet.append(tick);
      }
      if (value !== null && value !== undefined) {
        const marker = document.createElement("div"); marker.className = "bullet-current";
        marker.style.left = `${pos(value)}%`; marker.title = `현재: ${fmt(value,digits)}`;
        bullet.append(marker);
      }
    }
    card.append(bullet);
    const labels = document.createElement("div"); labels.className = "bullet-labels";
    labels.innerHTML = limits ? `<span>p20 ${fmt(limits.p20,digits)}</span><span>p80 ${fmt(limits.p80,digits)}</span><span>p95 ${fmt(limits.p95,digits)}</span>` : "<span>기준 없음</span>";
    card.append(labels);
    const bottom = document.createElement("div"); bottom.className = "feature-compare-bottom";
    const baseline = document.createElement("span"); baseline.textContent = "A / B / C 추세";
    const spark = svgEl("svg", { viewBox: "0 0 120 30", class: "mini-spark", "aria-label": `${name} 3구역 추세` });
    const all = state.data.zones.flatMap(z => state.byZone[z.id].map(w => metricValue(w,key)))
      .filter(v => typeof v === "number" && Number.isFinite(v));
    const min = Math.min(0,...all), max = Math.max(1e-6,...all);
    const colors = ["#078e8c", "#dc9b3d", "#8299a2"];
    state.data.zones.forEach((zone, zi) => {
      let d = "", open = false;
      for (const w of state.byZone[zone.id]) {
        const v = metricValue(w,key);
        if (typeof v !== "number" || !Number.isFinite(v)) { open = false; continue; }
        d += `${open ? "L" : "M"}${((w.time-10)/385*118+1).toFixed(1)} ${(28-(v-min)/(max-min)*26).toFixed(1)} `;
        open = true;
      }
      if (d) spark.append(svgEl("path", { d, fill: "none", stroke: colors[zi], "stroke-width": 1.6 }));
    });
    bottom.append(baseline,spark);card.append(bottom);container.append(card);
  }
}
function renderTrust() {
  const h = state.data.health;
  const values = [[fmt(h.count_mae,2),"인원 수 MAE · 명/사진"],
    [`${fmt(100*h.head_precision_20px,1)}%`,"Head Precision @20px"],
    [`${fmt(100*h.head_recall_20px,1)}%`,"Head Recall @20px"]];
  const metrics = $("trust-metrics"); metrics.replaceChildren();
  for (const [value,label] of values) {
    const item=document.createElement("div");item.className="trust-metric";
    const strong=document.createElement("strong");strong.textContent=value;
    const span=document.createElement("span");span.textContent=label;
    item.append(strong,span);metrics.append(item);
  }
  const notes = $("trust-notes");notes.replaceChildren();
  const c = h.grade_counts_by_zone.C_OUTLET;
  const messages = [
    [`C 구역 데이터 없음 ${c.null}/78개 구간`,false],
    [`최근접 거리 10cm 미만 ${fmt(100*h.near_10cm_share,1)}% (${h.near_10cm_valid_windows}개 구간). 가상 거리라 실제 간격과 달라.`,false],
    [`Box 중복 후보 ${h.high_iou_pairs}쌍. 짧은 거리만으로 중복 검출을 단정할 수 없어.`,true],
    [`역방향 신호 A ${h.opposing_signal_by_zone.A_INLET}/78. B·C는 기준값과 구분하기 어려워 제외했어.`,true],
    [`프레임 간격 1초와 가상 지형을 가정했어. 현장 위험 Label 검증은 아직 없어.`,false],
  ];
  for (const [message,neutral] of messages) {
    const item=document.createElement("div");item.className=`trust-note${neutral ? " neutral" : ""}`;
    item.textContent=message;notes.append(item);
  }
}
function renderChart(current) {
  const chart = $("history-chart");
  chart.replaceChildren();
  const rows = state.byZone[state.zone] || [];
  const key = state.metric;
  const values = rows.map(w => w.values[key]).filter(v => typeof v === "number" && Number.isFinite(v));
  const lowMetric = key === "mean_speed_mps" || key === "nearest_distance_p10_m";
  const percentile = lowMetric ? "p20" : "p80";
  $("limit-legend").innerHTML = `<i class="line threshold"></i>기준 분포 ${percentile}`;
  const limit = state.data.reference_limits_by_zone[state.zone]?.[key]?.[percentile];
  const top = Math.max(1, ...values, Number.isFinite(limit) ? limit : 0) * 1.1;
  const X0 = 45, X1 = 899, Y0 = 195, Y1 = 22;
  const x = (t) => X0 + (t / 399) * (X1 - X0);
  const y = (v) => Y0 - (v / top) * (Y0 - Y1);
  for (const fraction of [0, .5, 1]) {
    const yy = y(top * fraction);
    chart.append(svgEl("line", { x1: X0, x2: X1, y1: yy, y2: yy, class: "chart-grid" }));
    chart.append(svgEl("text", { x: 0, y: yy + 4, class: "chart-axis" }, fmt(top * fraction, top < 10 ? 1 : 0)));
  }
  for (const t of [0, 100, 200, 300, 399]) chart.append(svgEl("text", { x: x(t) - (t === 0 ? 0 : 12), y: 222, class: "chart-axis" }, `${t}s`));
  if (Number.isFinite(limit)) chart.append(svgEl("line", { x1: X0, x2: X1, y1: y(limit), y2: y(limit), class: "chart-limit" }));
  let path = "", open = false;
  for (const row of rows) {
    const value = row.values[key];
    if (typeof value !== "number" || !Number.isFinite(value)) { open = false; continue; }
    path += `${open ? "L" : "M"}${x(row.time).toFixed(1)} ${y(value).toFixed(1)} `;
    open = true;
  }
  if (path) chart.append(svgEl("path", { d: path, class: "chart-line" }));
  chart.append(svgEl("line", { x1: x(current.time), x2: x(current.time), y1: Y1, y2: Y0, class: "chart-cursor" }));
  const w = windowAt(state.zone, current.time);
  const value = w?.values[key];
  if (typeof value === "number" && Number.isFinite(value)) chart.append(svgEl("circle", { cx: x(w.time), cy: y(value), r: 5, class: "chart-dot" }));
}
// The original chart path remains the source of truth. This layer only changes its appearance.
function smoothChartPath(points) {
  if (points.length < 2) return "";
  const slopes = points.slice(1).map((point, i) => (point[1] - points[i][1]) / (point[0] - points[i][0]));
  const tangent = points.map((_, i) => {
    if (i === 0) return slopes[0];
    if (i === points.length - 1) return slopes.at(-1);
    const a = slopes[i - 1], b = slopes[i];
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  });
  let path = `M${points[0][0]} ${points[0][1]}`;
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1], [x1, y1] = points[i], step = (x1 - x0) / 3;
    path += ` C${(x0 + step).toFixed(1)} ${(y0 + tangent[i - 1] * step).toFixed(1)} ${(x1 - step).toFixed(1)} ${(y1 - tangent[i] * step).toFixed(1)} ${x1} ${y1}`;
  }
  return path;
}
function decorateChart() {
  const chart = $("history-chart"), original = chart.querySelector(".chart-line");
  if (!original) return;
  const segments = [];
  for (const match of original.getAttribute("d").matchAll(/([ML])([0-9.]+) ([0-9.]+)/g)) {
    if (match[1] === "M") segments.push([]);
    segments.at(-1).push([Number(match[2]), Number(match[3])]);
  }
  const defs = svgEl("defs"), gradient = svgEl("linearGradient", { id: "trend-fill", x1: "0%", y1: "0%", x2: "0%", y2: "100%" });
  gradient.append(svgEl("stop", { offset: "0%", "stop-color": "#3b82f6", "stop-opacity": ".16" }));
  gradient.append(svgEl("stop", { offset: "100%", "stop-color": "#3b82f6", "stop-opacity": "0" }));
  defs.append(gradient); chart.prepend(defs);
  const layer = svgEl("g", { class: "chart-presentation" });
  for (const points of segments) {
    const curve = smoothChartPath(points);
    if (!curve) continue;
    const first = points[0], last = points.at(-1);
    layer.append(svgEl("path", { d: `${curve} L${last[0]} 195 L${first[0]} 195 Z`, class: "chart-area" }));
    layer.append(svgEl("path", { d: curve, class: "chart-smooth" }));
  }
  original.after(layer);
}
function showChartTooltip(event) {
  const holder = event.currentTarget, tip = $("chart-tooltip");
  const box = holder.getBoundingClientRect(), fraction = (event.clientX - box.left) / box.width;
  const time = 399 * (fraction * 920 - 45) / 854;
  if (time < 0 || time > 399) { tip.hidden = true; return; }
  const rows = (state.byZone[state.zone] || []).filter(row => Number.isFinite(row.values[state.metric]));
  const nearest = rows.reduce((best, row) => !best || Math.abs(row.time - time) < Math.abs(best.time - time) ? row : best, null);
  if (!nearest) { tip.hidden = true; return; }
  const field = fieldInfo.find(item => item[0] === state.metric);
  tip.textContent = `${nearest.time}초  ·  ${field[1]} ${fmt(nearest.values[state.metric], field[3])} ${field[2]}`;
  tip.style.left = `${Math.min(Math.max(event.clientX - box.left, 90), box.width - 90)}px`;
  tip.style.top = `${Math.max(event.clientY - box.top - 43, 4)}px`;
  tip.hidden = false;
}
function render() {
  if (!state.data) return;
  const current = frame();
  $("timeline").value = String(state.offset);
  $("frame-label").textContent = `프레임 ${current.index} / ${state.data.last_frame}`;
  $("top-frame").textContent = `프레임 ${current.index}`;
  $("time-label").textContent = `가정 시각 ${String(Math.floor(current.time / 60)).padStart(2, "0")}:${String(current.time % 60).padStart(2, "0")}`;
  renderOverview(current);
  renderPhoto(current);
  renderMap(current);
  renderSignal(current);
  renderFeatureComparison(current);
  renderChart(current);
  decorateChart();
}
async function init() {
  try {
    const embedded = $("session-data");
    if (embedded) {
      state.data = JSON.parse(embedded.textContent);
    } else {
      const response = await fetch("/api/session");
      if (!response.ok) throw new Error(`데이터를 읽지 못했어 (${response.status})`);
      state.data = await response.json();
    }
    for (const zone of state.data.zones) state.byZone[zone.id] = [];
    for (const row of state.data.windows) state.byZone[row.zone].push(row);
    for (const rows of Object.values(state.byZone)) rows.sort((a, b) => a.time - b.time);
    $("timeline").max = String(state.data.frames.length - 1);
    $("play").addEventListener("click", () => state.timer ? stop() : start());
    $("previous").addEventListener("click", () => { stop(); setFrame(state.offset - 1); });
    $("next").addEventListener("click", () => { stop(); setFrame(state.offset + 1); });
    $("timeline").addEventListener("input", (event) => { stop(); setFrame(Number(event.target.value)); });
    $("speed").addEventListener("change", () => { if (state.timer) start(); });
    $("next-event").addEventListener("click", nextEvent);
    $("chart-metric").addEventListener("change", (event) => { state.metric = event.target.value; renderChart(frame()); decorateChart(); });
    document.querySelector(".chart-holder").addEventListener("mousemove", showChartTooltip);
    document.querySelector(".chart-holder").addEventListener("mouseleave", () => { $("chart-tooltip").hidden = true; });
    document.querySelectorAll(".top-nav a").forEach((link) => {
      link.addEventListener("click", () => {
        document.querySelectorAll(".top-nav a").forEach((item) => item.classList.remove("active"));
        link.classList.add("active");
      });
    });
    document.addEventListener("keydown", (event) => {
      if (["INPUT", "SELECT", "BUTTON"].includes(document.activeElement?.tagName)) return;
      if (event.key === "ArrowRight") { stop(); setFrame(state.offset + 1); }
      if (event.key === "ArrowLeft") { stop(); setFrame(state.offset - 1); }
      if (event.code === "Space") { event.preventDefault(); state.timer ? stop() : start(); }
    });
    const eventCount = state.data.windows.filter(w => w.grade !== null && w.grade >= 2).length;
    $("next-event").textContent = `다음 주의 시점 · ${eventCount}개 →`;
    renderTrust();
    setFrame(10);
  } catch (error) {
    $("error").hidden = false;
    $("error").textContent = `대시보드 데이터 오류: ${error.message}`;
  }
}
init();
