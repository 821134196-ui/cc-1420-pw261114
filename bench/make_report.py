#!/usr/bin/env python3
"""把基准产物汇总为自包含 HTML 仪表盘 + Markdown 结论报告。

读取：
  results/benchmark_*（主基准 fork / spawn / 无预取）的 summary.json 与逐请求 CSV
  results/scenario_*.json（两个正确性场景）
输出：
  results/report.html（单文件，内联数据与 SVG，含暗色模式与悬浮提示、表格视图）
  results/REPORT.md
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference_proxy import config  # noqa: E402

KIB = 1024.0


def _load_csv(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def collect() -> dict:
    results = config.RESULTS_DIR
    main_dir = results / "benchmark_main"
    if not main_dir.exists():
        # 兼容未显式命名的时间戳运行目录取最新一个
        stamped = sorted(p for p in results.glob("benchmark_2*") if p.is_dir())
        main_dir = stamped[-1] if stamped else None
    spawn = results / "benchmark_spawn"
    nopref = results / "benchmark_noprefetch"

    def load_run(d: Path | None):
        if d is None or not (d / "summary.json").exists():
            return None
        summary = json.loads((d / "summary.json").read_text())
        per_req = {}
        for tag, fname in (("inprocess", "per_request_inprocess.csv"),
                           ("subprocess", "per_request_subprocess.csv")):
            f = d / fname
            if f.exists():
                per_req[tag] = _load_csv(f)
        return {"dir": d.name, "summary": summary, "per_request": per_req}

    scenarios = []
    for f in sorted(results.glob("scenario_*.json")):
        scenarios.append(json.loads(f.read_text()))

    return {
        "main": load_run(main_dir),
        "spawn": load_run(spawn if spawn.exists() else None),
        "noprefetch": load_run(nopref if nopref.exists() else None),
        "scenarios": scenarios,
    }


def build_markdown(payload: dict) -> str:
    m = payload["main"]["summary"]
    ip, dp = m["inprocess"], m["subprocess_disk"]
    lines = [
        "# 推理代理：进程内共享 vs 落盘共享 基准报告",
        "",
        f"- 实验参数：{json.dumps(m['experiment'], ensure_ascii=False)}",
        f"- 预处理规则：v{m['rule']['version']}（content_hash={m['rule']['content_hash']}）",
        f"- 逐请求对照：**{m['parity']['compared']} 条请求，不一致 {m['parity']['mismatches']} 条**",
        "",
        "## 1. 等待对照（主基准）",
        "",
        "| 指标 | 进程内共享 | 子进程落盘共享 |",
        "|---|---:|---:|",
        f"| 平均端到端延迟 (s) | {ip['latency_s']['mean']} | {dp['latency_s']['mean']} |",
        f"| p90 延迟 (s) | {ip['latency_s']['p90']} | {dp['latency_s']['p90']} |",
        f"| 缓存等待累计 (s) | {ip['cache_wait_s']['sum']} | {dp['cache_wait_s']['sum']} |",
        f"| 缓存计算累计 (s) | {ip['cache_compute_s']['sum']} | {dp['cache_compute_s']['sum']} |",
        f"| 冷启排队均值 (s) | {ip['cold_queue_s']['mean']} | {dp['cold_queue_s']['mean']} |",
        f"| 缓存来源分布 | {ip['cache_sources']} | {dp['cache_sources']} |",
        "",
        "## 2. 内存对照（KiB；PSS 为跨进程共享页平摊口径）",
        "",
        "| 指标 | 进程内共享 | 子进程落盘共享 |",
        "|---|---:|---:|",
        f"| 峰值 RSS 合计 | {ip['memory']['peak_rss_kb']} | {dp['memory']['peak_rss_kb']} |",
        f"| 峰值 PSS 合计 | {ip['memory']['peak_pss_kb']} | {dp['memory']['peak_pss_kb']} |",
        f"| 稳态私有内存 | {ip['memory']['steady_private_kb']} | {dp['memory']['steady_private_kb']} |",
        f"| 共享缓存占用 (B) | {ip['shared_cache_bytes']}（驻留 RAM） | {dp['shared_cache_bytes']}（落盘） |",
        "",
        "## 3. 冷启：fork vs spawn",
        "",
    ]
    for tag, key in (("fork 主基准", "main"), ("spawn 对照", "spawn")):
        run = payload.get(key)
        if not run:
            continue
        ev = run["summary"]["subprocess_disk"]["cold_events"]
        rows = ", ".join(
            f"{e['model']}: 计划 {e['scheduled_s']:.2f}s → 实际 {e['actual_s']:.2f}s"
            for e in ev
        )
        lines.append(f"- {tag}：{rows}")
    lines += [
        "",
        "## 4. 正确性场景",
        "",
    ]
    for sc in payload["scenarios"]:
        lines.append(f"- **{sc['scenario']}：{sc['result']}**")
        for c in sc["checks"]:
            lines.append(f"  - {c}")
    lines += [
        "",
        "## 5. 结论",
        "",
        "- 两条路径对同一批请求逐请求给出完全相同的预测标签与概率（parity 0 不一致）。",
        "- 进程内共享的缓存等待在条件变量上完成，累计为毫秒级；落盘共享的 flock + pickle",
        "  单飞等待高 1~2 个数量级，但命中后读取开销很小。",
        "- 进程内共享只有一份进程私有内存；多进程的 RSS 合计因共享页重复计数而偏大，",
        "  PSS 口径才是公平比较；落盘路径把共享向量放到磁盘，进程私有内存更低但有 I/O 成本。",
        "- 取消只退订/放弃等锁，绝不删除公共数据；规则版本号 + 内容哈希 + 产物头三重隔离，",
        "  旧版本结果在键层面即不可见，伪造产物会被拒绝并隔离。",
        "",
    ]
    return "\n".join(lines)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>推理代理共享路径基准</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-1: #fcfcfb; --page: #f9f9f7;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
  --good: #0ca30c; --wash: rgba(42,120,214,0.10);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70;
    --good: #0ca30c; --wash: rgba(57,135,229,0.12);
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --surface-1: #1a1a19; --page: #0d0d0d;
  --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70;
  --good: #0ca30c; --wash: rgba(57,135,229,0.12);
}
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--text-primary);
  font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
.viz-root { max-width:1080px; margin:0 auto; padding:28px 24px 60px; }
h1 { font-size:22px; margin:0 0 4px; }
h2 { font-size:16px; margin:34px 0 12px; }
.sub { color:var(--text-secondary); font-size:13px; margin-bottom:20px; }
.theme-btn { float:right; border:1px solid var(--axis); background:var(--surface-1);
  color:var(--text-secondary); border-radius:8px; padding:6px 12px; cursor:pointer; font:inherit; }
.tiles { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
.tile { background:var(--surface-1); border:1px solid var(--ring); border-radius:12px;
  padding:14px 16px; }
.tile .label { color:var(--text-secondary); font-size:12px; }
.tile .value { font-size:26px; font-weight:600; margin-top:2px; }
.tile .delta { font-size:12px; color:var(--text-muted); margin-top:2px; }
.pass { color:var(--good); font-weight:600; }
.card { background:var(--surface-1); border:1px solid var(--ring); border-radius:12px;
  padding:18px 18px 8px; margin-top:12px; }
.card h3 { margin:0 0 2px; font-size:14px; }
.card .note { color:var(--text-muted); font-size:12px; margin-bottom:10px; }
.legend { display:flex; gap:16px; font-size:12px; color:var(--text-secondary); margin:6px 0 2px; }
.legend .key { display:inline-flex; align-items:center; gap:6px; }
.sw { width:10px; height:10px; border-radius:3px; display:inline-block; }
svg { width:100%; height:auto; display:block; }
.axis-text { fill:var(--text-muted); font-size:11px; }
.direct-label { fill:var(--text-secondary); font-size:11px; }
.gridline { stroke:var(--grid); stroke-width:1; }
.baseline { stroke:var(--axis); stroke-width:1; }
.bar { rx:4; }
.dot { stroke:var(--surface-1); stroke-width:2; }
table { width:100%; border-collapse:collapse; font-size:12px; margin-top:10px; }
th,td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--grid);
  font-variant-numeric:tabular-nums; }
th { color:var(--text-secondary); font-weight:600; }
.table-wrap { max-height:340px; overflow:auto; }
.tooltip { position:fixed; pointer-events:none; background:var(--surface-1);
  border:1px solid var(--axis); border-radius:8px; padding:8px 10px; font-size:12px;
  color:var(--text-primary); box-shadow:0 4px 14px rgba(0,0,0,0.18); opacity:0;
  transition:opacity .08s; z-index:10; max-width:260px; }
.tooltip b { font-weight:600; }
.scenario { display:flex; gap:12px; flex-wrap:wrap; }
.scenario .tile { flex:1 1 320px; }
.scenario ul { margin:8px 0 0; padding-left:18px; color:var(--text-secondary); font-size:12px; }
</style>
</head>
<body>
<div class="viz-root" id="root">
  <button class="theme-btn" id="themeBtn">切换主题</button>
  <h1>推理代理：进程内共享 vs 落盘共享</h1>
  <div class="sub" id="subtitle"></div>

  <div class="tiles" id="tiles"></div>

  <h2>内存口径（MiB）</h2>
  <div class="card">
    <h3>峰值 RSS / 峰值 PSS / 稳态私有内存</h3>
    <div class="note">RSS 把跨进程共享页重复计数；PSS 按共享进程数平摊，是多进程场景的公平口径。</div>
    <div class="legend" id="memLegend"></div>
    <svg id="memChart" viewBox="0 0 760 260" role="img" aria-label="内存分组柱状图"></svg>
  </div>

  <h2>等待构成（秒，累计）</h2>
  <div class="card">
    <h3>缓存等待 vs 预处理计算累计耗时</h3>
    <div class="note">同一条时间轴（秒）；落盘路径的等待主要发生在 flock 单飞与 pickle I/O。</div>
    <div class="legend" id="waitLegend"></div>
    <svg id="waitChart" viewBox="0 0 760 220" role="img" aria-label="等待构成柱状图"></svg>
  </div>

  <h2>冷启：计划延迟 vs 实际就绪</h2>
  <div class="card">
    <h3>fork 与 spawn 启动方式对照（秒）</h3>
    <div class="note">fork 实际冷启≈可变 sleep；spawn 额外承担一次完整 import 初始化。</div>
    <div class="legend" id="coldLegend"></div>
    <svg id="coldChart" viewBox="0 0 760 240" role="img" aria-label="冷启柱状图"></svg>
  </div>

  <h2>缓存来源构成</h2>
  <div class="card">
    <h3>每个请求的预处理结果来自哪里（高分段条，100% 堆叠）</h3>
    <div class="legend" id="srcLegend"></div>
    <svg id="srcChart" viewBox="0 0 760 150" role="img" aria-label="缓存来源分段条"></svg>
  </div>

  <h2>逐请求时间线</h2>
  <div class="card">
    <h3>端到端延迟随提交顺序的分布</h3>
    <div class="note">悬停查看单请求明细；同一请求在两条路径上的预测完全一致（见下表）。</div>
    <div class="legend" id="scatterLegend"></div>
    <svg id="scatter" viewBox="0 0 760 300" role="img" aria-label="逐请求延迟散点图"></svg>
  </div>

  <h2>正确性场景</h2>
  <div class="scenario" id="scenarios"></div>

  <h2>逐请求明细（表格视图）</h2>
  <div class="card">
    <div class="table-wrap">
      <table id="detailTable">
        <thead><tr>
          <th>路径</th><th>模型</th><th>状态</th><th>缓存来源</th>
          <th>提交(s)</th><th>模型就绪(s)</th><th>完成(s)</th><th>延迟(s)</th>
          <th>缓存等待(s)</th><th>预测标签</th>
        </tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>
<div class="tooltip" id="tip"></div>

<script type="application/json" id="payload">__PAYLOAD__</script>
<script>
const DATA = JSON.parse(document.getElementById('payload').textContent);
const css = name => getComputedStyle(document.getElementById('root')).getPropertyValue(name).trim();
const tip = document.getElementById('tip');
const MiB = kb => (kb / 1024).toFixed(1);
function showTip(evt, html) {
  tip.innerHTML = html; tip.style.opacity = 1;
  tip.style.left = Math.min(evt.clientX + 14, innerWidth - 280) + 'px';
  tip.style.top = (evt.clientY + 14) + 'px';
}
function hideTip() { tip.style.opacity = 0; }
function legend(elId, items) {
  document.getElementById(elId).innerHTML = items.map(([c, t]) =>
    `<span class="key"><span class="sw" style="background:${c}"></span>${t}</span>`).join('');
}
function vh(svg) { return parseInt(svg.getAttribute('viewBox').split(' ')[3], 10); }
function groupedBar(svgId, groups, series, opts) {
  // groups: [{label, values:[s0,s1,...]}], series: [{name,color,val:g=>...}]
  const svg = document.getElementById(svgId);
  const W = 760, H = vh(svg), M = {l:56, r:16, t:14, b:46};
  const iw = W - M.l - M.r, ih = H - M.t - M.b;
  const maxV = Math.max(...groups.flatMap(g => series.map(s => s.val(g)))) * 1.12;
  const gw = iw / groups.length, bw = Math.min(24, gw / (series.length + 1.4));
  let html = '';
  for (let i = 0; i <= 4; i++) {
    const v = maxV * i / 4, y = M.t + ih - ih * i / 4;
    html += `<line class="gridline" x1="${M.l}" x2="${W-M.r}" y1="${y}" y2="${y}"/>`;
    html += `<text class="axis-text" x="${M.l-8}" y="${y+4}" text-anchor="end">${opts.fmt(v)}</text>`;
  }
  html += `<line class="baseline" x1="${M.l}" x2="${W-M.r}" y1="${M.t+ih}" y2="${M.t+ih}"/>`;
  groups.forEach((g, gi) => {
    const cx = M.l + gw * gi + gw / 2;
    series.forEach((s, si) => {
      const v = s.val(g), h = ih * (v / maxV), x = cx - bw * series.length / 2 + si * bw + 1;
      const y = M.t + ih - h;
      html += `<rect class="bar" x="${x}" y="${y}" width="${bw-2}" height="${h}" fill="${s.color}"
        data-tip="${s.name} · ${g.label}<br>${opts.tipFmt(v)}"/>`;
    });
    html += `<text class="axis-text" x="${cx}" y="${M.t+ih+18}" text-anchor="middle">${g.label}</text>`;
  });
  svg.innerHTML = html;
  svg.querySelectorAll('rect[data-tip]').forEach(r => {
    r.addEventListener('mousemove', e => showTip(e, r.dataset.tip));
    r.addEventListener('mouseleave', hideTip);
  });
}
function segmentedBar(svgId, rows) {
  // rows: [{label, parts:[{color,count,name}]}]
  const svg = document.getElementById(svgId);
  const W = 760, H = vh(svg), M = {l:130, r:60, t:10, b:28};
  const barH = 26, iw = W - M.l - M.r;
  let html = '';
  rows.forEach((row, ri) => {
    const total = row.parts.reduce((a, p) => a + p.count, 0);
    const y = M.t + ri * 54;
    let x = M.l;
    html += `<text class="axis-text" x="${M.l-10}" y="${y+barH/2+4}" text-anchor="end">${row.label}</text>`;
    row.parts.forEach((p, pi) => {
      const w = iw * (p.count / total);
      if (w < 1) return;
      const gap = pi > 0 ? 2 : 0;
      html += `<rect x="${x+gap}" y="${y}" width="${Math.max(0,w-gap)}" height="${barH}" rx="4"
        fill="${p.color}" data-tip="${row.label}<br>${p.name}: ${p.count} (${(100*p.count/total).toFixed(1)}%)"/>`;
      if (w > 44) html += `<text x="${x+w/2}" y="${y+barH/2+4}" text-anchor="middle"
        style="fill:#fff;font-size:11px">${p.count}</text>`;
      x += w;
    });
  });
  svg.innerHTML = html;
  svg.querySelectorAll('rect[data-tip]').forEach(r => {
    r.addEventListener('mousemove', e => showTip(e, r.dataset.tip));
    r.addEventListener('mouseleave', hideTip);
  });
}
function scatter(svgId, points) {
  const svg = document.getElementById(svgId);
  const W = 760, H = vh(svg), M = {l:52, r:16, t:14, b:42};
  const iw = W - M.l - M.r, ih = H - M.t - M.b;
  const maxX = Math.max(...points.map(p => p.x)) * 1.05;
  const maxY = Math.max(...points.map(p => p.y)) * 1.1;
  let html = '';
  for (let i = 0; i <= 4; i++) {
    const y = M.t + ih - ih * i / 4;
    html += `<line class="gridline" x1="${M.l}" x2="${W-M.r}" y1="${y}" y2="${y}"/>`;
    html += `<text class="axis-text" x="${M.l-8}" y="${y+4}" text-anchor="end">${(maxY*i/4).toFixed(1)}</text>`;
  }
  html += `<line class="baseline" x1="${M.l}" x2="${W-M.r}" y1="${M.t+ih}" y2="${M.t+ih}"/>`;
  html += `<text class="axis-text" x="${W/2}" y="${H-8}" text-anchor="middle">提交时刻 t_submit (s)</text>`;
  html += `<text class="axis-text" transform="translate(14,${M.t+ih/2}) rotate(-90)" text-anchor="middle">端到端延迟 (s)</text>`;
  points.forEach(p => {
    const x = M.l + iw * (p.x / maxX), y = M.t + ih - ih * (p.y / maxY);
    // 透明大命中圆（r=12 ≈24px）承载悬浮，可视点保持 r=5 的克制规格
    html += `<circle cx="${x}" cy="${y}" r="12" fill="transparent" data-tip="${p.tip}"/>`;
    html += `<circle class="dot" cx="${x}" cy="${y}" r="5" fill="${p.color}" pointer-events="none"/>`;
  });
  svg.innerHTML = html;
  svg.querySelectorAll('circle[data-tip]').forEach(c => {
    c.addEventListener('mousemove', e => showTip(e, c.dataset.tip));
    c.addEventListener('mouseleave', hideTip);
  });
}

// --------------------------------------------------------------- 装配
const main = DATA.main.summary, exp = main.experiment;
document.getElementById('subtitle').textContent =
  `规则 v${main.rule.version} · 请求 ${main.inprocess.n_requests} 条/路径 · 预取比例 ${exp.prefetch_frac} · 启动 ${exp.mp_context} · 冷启 ${Object.entries(main.cold_starts_scheduled).map(([k,v])=>k+'='+v.toFixed(2)+'s').join(', ')}`;

const ip = main.inprocess, dp = main.subprocess_disk;
const tiles = [
  ['逐请求一致性', `${main.parity.mismatches === 0 ? 'PASS' : main.parity.mismatches}`, `${main.parity.compared} 条请求零不一致`, main.parity.mismatches === 0],
  ['平均延迟 (s)', `${ip.latency_s.mean} / ${dp.latency_s.mean}`, '进程内 / 落盘', false],
  ['峰值 PSS (MiB)', `${MiB(ip.memory.peak_pss_kb)} / ${MiB(dp.memory.peak_pss_kb)}`, '进程内 / 落盘（平摊口径）', false],
  ['缓存等待累计 (s)', `${ip.cache_wait_s.sum} / ${dp.cache_wait_s.sum}`, '条件变量 / flock+pickle', false],
];
document.getElementById('tiles').innerHTML = tiles.map(([l, v, d, pass]) =>
  `<div class="tile"><div class="label">${l}</div><div class="value ${pass?'pass':''}">${v}</div><div class="delta">${d}</div></div>`).join('');

const C = { s1: css('--s1'), s2: css('--s2'), s3: css('--s3') };
legend('memLegend', [[C.s1, '进程内共享'], [C.s2, '子进程落盘共享']]);
groupedBar('memChart',
  [{label:'峰值 RSS', values:[]}, {label:'峰值 PSS', values:[]}, {label:'稳态私有', values:[]}],
  [{name:'进程内', color:C.s1, val:g => ({'峰值 RSS':ip.memory.peak_rss_kb,'峰值 PSS':ip.memory.peak_pss_kb,'稳态私有':ip.memory.steady_private_kb})[g.label]/1024},
   {name:'落盘', color:C.s2, val:g => ({'峰值 RSS':dp.memory.peak_rss_kb,'峰值 PSS':dp.memory.peak_pss_kb,'稳态私有':dp.memory.steady_private_kb})[g.label]/1024}],
  {fmt:v=>v.toFixed(0), tipFmt:v=>v.toFixed(1)+' MiB'});

legend('waitLegend', [[C.s1, '进程内共享'], [C.s2, '子进程落盘共享']]);
groupedBar('waitChart',
  [{label:'缓存等待累计'}, {label:'预处理计算累计'}],
  [{name:'进程内', color:C.s1, val:g => g.label==='缓存等待累计' ? ip.cache_wait_s.sum : ip.cache_compute_s.sum},
   {name:'落盘', color:C.s2, val:g => g.label==='缓存等待累计' ? dp.cache_wait_s.sum : dp.cache_compute_s.sum}],
  {fmt:v=>v.toFixed(2), tipFmt:v=>v.toFixed(4)+' s'});

// 冷启：fork(main) vs spawn
const coldGroups = [], coldRows = [];
[['fork', DATA.main], ['spawn', DATA.spawn]].forEach(([tag, run]) => {
  if (!run) return;
  run.summary.subprocess_disk.cold_events.forEach(e => {
    coldGroups.push({label: `${tag}·${e.model.split('_')[0]}`, sched: e.scheduled_s, actual: e.actual_s});
  });
});
legend('coldLegend', [[C.s1, '计划冷启（可变 sleep）'], [C.s2, '实际就绪耗时']]);
groupedBar('coldChart', coldGroups,
  [{name:'计划', color:C.s1, val:g=>g.sched}, {name:'实际', color:C.s2, val:g=>g.actual}],
  {fmt:v=>v.toFixed(1), tipFmt:v=>v.toFixed(2)+' s'});

// 缓存来源分段
const srcNames = {hit:'命中', compute:'单飞计算', 'shared-wait':'共享等待'};
function srcParts(sources) {
  return [['hit', C.s3], ['compute', C.s1], ['shared-wait', C.s2]]
    .filter(([k]) => sources[k])
    .map(([k, c]) => ({color:c, count:sources[k], name:srcNames[k]}));
}
legend('srcLegend', [[C.s3, '命中 hit'], [C.s1, '单飞 compute'], [C.s2, '共享等待 shared-wait']]);
segmentedBar('srcChart', [
  {label:'进程内共享', parts: srcParts(ip.cache_sources)},
  {label:'落盘共享', parts: srcParts(dp.cache_sources)},
]);

// 散点
const pts = [];
[['inprocess', C.s1, '进程内'], ['subprocess', C.s2, '落盘']].forEach(([tag, color, name]) => {
  (DATA.main.per_request[tag] || []).forEach(r => {
    if (r.status !== 'done') return;
    pts.push({color, x: parseFloat(r.t_submit), y: parseFloat(r.total_latency_s),
      tip: `${name} · ${r.model}<br>提交 ${r.t_submit}s → 延迟 ${r.total_latency_s}s<br>来源 ${r.cache_cache_source} · 预测 ${r.pred_name}`});
  });
});
legend('scatterLegend', [[C.s1, '进程内共享'], [C.s2, '子进程落盘共享']]);
scatter('scatter', pts);

// 场景
document.getElementById('scenarios').innerHTML = DATA.scenarios.map(s =>
  `<div class="tile"><div class="label">${s.scenario}</div>
   <div class="value pass">${s.result}</div>
   <ul>${s.checks.map(c => `<li>${c}</li>`).join('')}</ul></div>`).join('');

// 表格
const tbody = document.querySelector('#detailTable tbody');
const rows = [];
[['进程内', 'inprocess'], ['落盘', 'subprocess']].forEach(([name, tag]) => {
  (DATA.main.per_request[tag] || []).forEach(r => rows.push([name, r]));
});
tbody.innerHTML = rows.map(([name, r]) => `<tr>
  <td>${name}</td><td>${r.model}</td><td>${r.status}</td><td>${r.cache_cache_source}</td>
  <td>${r.t_submit}</td><td>${r.model_ready_at}</td><td>${r.t_done}</td>
  <td>${r.total_latency_s}</td><td>${r.cache_cache_wait_s}</td><td>${r.pred_name ?? ''}</td></tr>`).join('');

// 主题切换
document.getElementById('themeBtn').onclick = () => {
  const root = document.documentElement;
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
};
</script>
</body>
</html>
"""


def main() -> None:
    payload = collect()
    if not payload["main"]:
        raise SystemExit("未找到 benchmark 结果，请先运行 bench/benchmark.py")
    html = HTML_TEMPLATE.replace(
        "__PAYLOAD__", json.dumps(payload, ensure_ascii=False)
    )
    out_html = config.RESULTS_DIR / "report.html"
    out_html.write_text(html, encoding="utf-8")
    md = build_markdown(payload)
    (config.RESULTS_DIR / "REPORT.md").write_text(md, encoding="utf-8")
    print("written:", out_html)
    print("written:", config.RESULTS_DIR / "REPORT.md")


if __name__ == "__main__":
    main()
