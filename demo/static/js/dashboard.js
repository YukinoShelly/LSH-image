(() => {
  "use strict";
  const element = id => document.getElementById(id);
  const title = element("expTitle"), description = element("expDescription");
  const container = element("expChart"), filter = element("expFilter");
  const panels = {
    e02: ["E2 理论与实测", "SimHash 的预测与实测结果", "正例召回衡量 Holidays 标注正例进入候选集的比例。仅 S 档 Spark 单探针实验附有同批理论值。", r => r.group],
    e03: ["E3 端到端检索", "检索质量与精排开销", "召回率@100 以全库精确余弦的前 100 名为参照。候选率越高，重排需要计算的图片越多。", r => r.radius != null ? "签名筛选 · " + r.tier : r.bits ? "二次筛选 · S / M" : r.tier + " · " + r.b + " × " + r.r],
    e04: ["E4 数据规模", "图库规模与建索引耗时", "曲线来自合成向量，独立标记为真实图库。每个点取三次运行的中位数，单位为秒。", null],
    e05: ["E5 并行度", "分区数与建索引耗时", "对比不同工作节点数下的运行时间。每个点取三次运行的中位数，单位为秒。", r => r.algo],
    e01: ["E1 特征消融", "特征选择与消融", "每组使用同一图库进行精确余弦检索，按 Holidays 查询计算平均精度均值。不同档位请分开比较。", r => r.tier],
    e06: ["E6 哈希对比", "更换相似度后能找回多少近邻？", "S 档 500 个查询。两种召回率分别使用精确余弦和广义 Jaccard 的前 100 名作为参照。候选耗时按本机批量运算统计。", r => r.hashes + " 个哈希值"],
    e08: ["E8 热桶", "减少候选对会损失多少匹配？", "保留率的分母是未限制桶大小时通过验证的边数。横轴数字是每桶上限。", r => r.algo],
    e09: ["E9 随机种子", "更换投影矩阵后的检索表现", "每个探针档位复验五个种子。标注正例召回和候选率按查询求平均。", r => "m = " + r.m],
    e10: ["E10 重排", "广播与连接重排的运行时间", "S-real 使用真实图片。其余配置使用合成向量，P32 表示改用 32 个分区。", null],
    e11: ["E11 聚类", "筛选阈值与簇纯度", "只统计至少含两张图片的连通分量。MIH 阈值由汉明距离换算。", r => r.algo],
    e12: ["E12 建桶", "同一份倒排索引的两种构建方式", "两套引擎读取相同的分带键与图片编号。表中给出输入记录、输出桶数和耗时。", null],
    e13: ["E13 MLlib", "Spark MLlib 近邻基准", "MINI 档共 33 个查询。随机投影对照单位向量的欧氏距离，MinHash 对照多重集的 Jaccard 距离。", null],
    e07: ["E7 近重复", "不同阈值下的精确率与召回率", "每张变体对应一张原图。曲线按验证阈值逐步放宽绘制，未召回的真匹配计入漏检。", r => r.split ? ({all:"几何校验 · 全部", dev:"几何校验 · 开发集", holdout:"几何校验 · 留出集"})[r.split] : r.attack]
  };
  const attacks = { strong: "强变换 · Copydays", control_crop: "裁剪 · 本地对照",
    control_jpeg: "JPEG · 本地对照", crop: "裁剪 · Copydays", jpeg: "JPEG · Copydays" };
  const percent = v => v == null ? "—" : (100 * v).toFixed(2) + "%";
  const point = v => v == null ? null : +(100 * v).toFixed(3);
  const config = r => r.b + " × " + r.r;
  const names = { union: "两路并集", simhash: "SimHash", minhash: "MinHash" };
  const distinct = list => [...new Set(list)];
  function table(header, rows) {
    const head = document.querySelector("#expRunsTableWrap thead tr");
    const body = element("expRunsTbody");
    head.replaceChildren();
    body.replaceChildren();
    header.forEach(text => { const cell = document.createElement("th"); cell.textContent = text; head.appendChild(cell); });
    for (const cells of rows) {
      const row = body.insertRow();
      for (const value of cells) row.insertCell().textContent = value;
    }
  }

  let chart;
  function draw(key, rows) {
    const series = [];
    const line = (name, data, type = "line") => series.push({
      name, data, type, symbolSize: type === "scatter" ? 13 : 6, barMaxWidth: 60,
      showSymbol: key !== "e07", lineStyle: { width: 2.5 }
    });
    let x, yPercent = true;
    if (key === "e02") {
      rows.sort((a,b) => a.r - b.r || a.b - b.b);
      x = rows.map(config);
      for (const [metric, label] of [["R_hat","预测正例召回"],["recall","实测正例召回"],
        ["C_hat","预测候选率"],["cand_rate","实测候选率"]]) {
        if (rows.some(r => r[metric] != null)) line(label, rows.map(r => point(r[metric])));
      }
      table(["b × r","预测正例召回","实测正例召回","预测候选率","实测候选率"],
        rows.map(r => [config(r), ...[r.R_hat,r.recall,r.C_hat,r.cand_rate].map(percent)]));
    } else if (key === "e03" && rows[0].radius != null) {
      const first = rows[0];
      description.textContent = "每次扫描 " + first.signatures_scanned.toLocaleString("zh-CN") +
        " 条 " + first.bits + " 位签名，仅精排汉明距离 ≤ " + first.radius +
        " 的图片。下表按五个种子列出 500 次查询的结果，耗时不含特征提取和暴力对照。";
      x = rows.map((_, i) => "种子 " + (i + 1));
      line("召回率@100", rows.map(r => point(r.recall_at_100)), "bar");
      line("精排比例", rows.map(r => point(r.cand_rate)), "bar");
      table(["投影种子","精排比例","单次最高","召回率@100","mAP@100","mAP 损失","搜索中位数"],
        rows.map(r => [r.seed, percent(r.cand_rate), percent(r.max_rate), percent(r.recall_at_100),
          r.map_at_100.toFixed(5), r.map_loss.toFixed(6), r.median_search_ms.toFixed(2) + " ms"]));
    } else if (key === "e03" && rows[0].bits) {
      description.textContent = "128 个分带，每带 8 位，m=1。用 4096 位签名在已命中的候选中筛选，最多对全库的 5% 做余弦重排。原始候选率仍按所有命中计。";
      x = rows.map(r => r.tier + " 档");
      line("原始候选率", rows.map(r => point(r.raw_cand_rate)), "bar");
      line("精确重排比例", rows.map(r => point(r.rerank_rate)), "bar");
      line("筛后召回率@100", rows.map(r => point(r.recall_at_100)), "bar");
      table(["档位","原始候选率","重排比例","筛前召回率","筛后召回率","mAP@100"],
        rows.map(r => [r.tier, percent(r.raw_cand_rate),(r.rerank_rate*100).toFixed(4)+"%",
          percent(r.raw_recall_at_100), percent(r.recall_at_100),r.map_at_100.toFixed(5)]));
    } else if (key === "e03") {
      description.textContent = panels.e03[2];
      rows.sort((a,b) => a.m - b.m);
      x = rows.map(r => "m = " + r.m);
      line("召回率@100", rows.map(r => point(r.recall_at_100)));
      line("候选率", rows.map(r => point(r.cand_rate)));
      line("检索 mAP", rows.map(r => point(r.lsh_map)));
      table(["额外探针","召回率@100","候选率","检索 mAP"],
        rows.map(r => [r.m, percent(r.recall_at_100), percent(r.cand_rate), r.lsh_map.toFixed(4)]));
    } else if (key === "e04") {
      yPercent = false;
      rows.sort((a,b) => a.records - b.records);
      for (const source of distinct(rows.map(r => r.source)).sort().reverse()) {
        line(source === "real" ? "真实图库" : "合成向量",
          rows.filter(r => r.source === source).map(r => [r.records, r.median_s]),
          source === "real" ? "scatter" : "line");
      }
      table(["数据来源","图片 / 向量数","中位耗时（秒）"],
        rows.map(r => [r.source === "real" ? "真实图库" : "合成向量", r.records.toLocaleString(), r.median_s]));
    } else if (key === "e05") {
      yPercent = false;
      x = distinct(rows.map(r => r.partitions)).sort((a,b) => a - b);
      for (const n of distinct(rows.map(r => r.workers))) {
        line(n + " 个工作节点", x.map(p => rows.find(r => r.workers === n && r.partitions === p)?.median_s ?? null));
      }
      x = x.map(p => p + " 分区");
      table(["算法","工作节点","分区数","中位耗时（秒）"],
        rows.map(r => [names[r.algo] || r.algo, r.workers, r.partitions, r.median_s]));
    } else if (key === "e06") {
      x = rows.map(r => names[r.algo] + " " + config(r));
      line("余弦召回", rows.map(r => point(r.recall_cosine)), "bar");
      line("Jaccard 召回", rows.map(r => point(r.recall_jaccard)), "bar");
      line("候选率", rows.map(r => point(r.cand_rate)));
      table(["方法","分带","余弦召回","Jaccard 召回","候选率","mAP@100","均方误差","理论方差","候选耗时（秒）"],
        rows.map(r => [names[r.algo],config(r),percent(r.recall_cosine),percent(r.recall_jaccard),
          percent(r.cand_rate),r.map_at_k.toFixed(4),r.mse ?? "—",r.theory_mse ?? "—",r.candidate_s.toFixed(3)]));
    } else if (key === "e08") {
      const modes = {none:"无限制",truncate:"截断",split:"细分"};
      x = rows.map(r => modes[r.mode] + (r.cap ?? ""));
      line("边保留率",rows.map(r => point(r.recall_vs_none)), "bar");
      table(["处理方法","保留边数","边保留率","耗时（秒）"],rows.map((r,i) =>
        [x[i],r.edges,percent(r.recall_vs_none),r.elapsed_s]));
    } else if (key === "e09") {
      x = rows.map(r => String(r.seed_base));
      line("正例召回",rows.map(r => point(r.recall)));
      line("mAP",rows.map(r => point(r.map)));
      line("候选率",rows.map(r => point(r.cand_rate)));
      table(["种子","mAP","正例召回","候选率"],rows.map(r =>
        [r.seed_base,r.map.toFixed(5),percent(r.recall),percent(r.cand_rate)]));
    } else if (key === "e10") {
      yPercent = false;
      x = distinct(rows.map(r => r.label));
      for (const mode of ["broadcast","join"]) {
        line(mode, x.map(label => rows.find(r => r.label === label && r.rerank === mode)?.median_s ?? null),"bar");
      }
      table(["数据","分区","重排","中位耗时（秒）","最小 Top-k 重合率"],rows.map(r =>
        [r.label,r.partitions,r.rerank,r.median_s,percent(r.min_topk_overlap)]));
    } else if (key === "e11") {
      rows.sort((a,b) => a.threshold-b.threshold);
      x = rows.map(r => String(r.threshold));
      line("多图簇纯度",rows.map(r => point(r.purity_multi)));
      table(["阈值","簇数","最大簇","迭代轮数","纯度"],rows.map(r =>
        [r.threshold,r.clusters,r.largest,r.iterations,percent(r.purity_multi)]));
    } else if (key === "e12") {
      yPercent = false;
      x = rows.map(r => r.engine);
      line("中位耗时",rows.map(r => r.median_s),"bar");
      table(["引擎","输入行数","桶数","中位耗时（秒）"], rows.map(r =>
        [r.engine,r.input_pairs,r.buckets,r.median_s]));
    } else if (key === "e13") {
      x = rows.map(r => r.algo === "brp" ? "随机投影" : "MinHash");
      line("召回率@100",rows.map(r => point(r.recall)),"bar");
      table(["模型","距离核对数","最大误差","召回率","建索引（秒）","查询总计（秒）"],rows.map((r,i) =>
        [x[i],r.compared,r.max_distance_error.toExponential(2),percent(r.recall),r.build_s,r.query_s]));
    } else if (key === "e01") {
      x = rows.map(r => r.feature.replace("dinov2+", "+"));
      line("暴力检索 mAP", rows.map(r => point(r.brute_map)), "bar");
      table(["档位","特征","mAP"], rows.map(r => [r.tier,r.feature,r.brute_map.toFixed(4)]));
    } else if (key === "e07" && rows[0].split) {
      description.textContent = "每组分别测试原图在库和移除原图两种情况。图中为原图在库时的召回率。最后一列记录移除原图后仍给出匹配的查询次数。按原图编号分组留出，裁剪和 JPEG 为本地对照。";
      const kinds = distinct(rows.map(r => r.attack));
      x = kinds.map(id => attacks[id] || id);
      for (const method of ["union","geometry"]) {
        line(method === "union" ? "双路并集" : "局部几何校验", kinds.map(kind =>
          point(rows.find(r => r.attack === kind && r.method === method)?.recall)), "bar");
      }
      table(["变换","方法","查询数","精确率","召回率","误报","漏检","原图移除后误认"],
        rows.map(r => [attacks[r.attack] || r.attack, r.method === "union" ? "双路并集" : "局部几何校验",
          r.queries, percent(r.precision), percent(r.recall), r.fp, r.fn, r.absent_false_accepts]));
    } else {
      description.textContent = panels.e07[2];
      for (const method of distinct(rows.map(r => r.method))) {
        line(names[method] || method, rows.filter(r => r.method === method).map(r => [point(r.recall), point(r.precision)]));
      }
      table(["方法","汉明上限","余弦下限","精确率","召回率","F1","误报","漏检"], rows.map(r =>
        [names[r.method] || r.method, r.hd_max ?? "—", r.cos_min ?? "—", percent(r.precision),
          percent(r.recall), r.f1.toFixed(4), r.fp, r.fn]));
    }
    element("expFile").textContent = "数据文件  " + rows[0].file +
      (key === "e02" && rows.some(r => r.R_hat != null) ? "  ·  params_grid_s.csv" : "");
    if (!window.echarts) { container.textContent = "图表未加载，可查看下方数据表。"; return; }
    if (!chart) {
      chart = echarts.init(container, null, {renderer:"svg"});
      new ResizeObserver(() => { if (container.clientWidth) chart.resize(); }).observe(container);
    }
    const pr = key === "e07" && !rows[0].split;
    const axisStyle = { axisLabel: { color:"#575652" }, splitLine: {lineStyle: {color:"#eeede8"}} };
    chart.setOption({
      animation: false, textStyle: {fontFamily:"inherit"}, color:["#2454bb","#df722d","#168572","#9450ac"],
      tooltip: { trigger:x ? "axis" : "item", renderMode:"richText", confine:true },
      legend: {top:4, type:"scroll", itemGap:16, textStyle:{color:"#44433f"}},
      grid: {left:10, right:24, top:60, bottom:pr ? 40 : 14, containLabel:true},
      xAxis: x ? {type:"category", data:x, axisLabel:{rotate:x.length > 6 ? 38 : 0, hideOverlap:true}}
        : { ...axisStyle, type:"value", min:0, max:pr ? 100 : null, name:pr ? "召回率（%）" : "",
          nameLocation:"middle", nameGap:28, axisLabel:{hideOverlap:true,formatter:v => pr ? v + "%" : v/1000 + "k"} },
      yAxis: { ...axisStyle, type:"value", min:0, max:yPercent ? 100 : null,
        name:pr ? "精确率" : "", axisLabel:{formatter:yPercent ? "{value}%" : "{value} s"} },
      series
    }, true);
  }

  window.renderDashboard = runs => {
    const tabs = element("expTabs");
    element("dashboard").hidden = false;
    tabs.replaceChildren();
    for (const [key, [label, heading, note, group]] of Object.entries(panels).sort(([a], [b]) => a.localeCompare(b))) {
      const rows = runs.filter(r => r.exp === key);
      if (!rows.length) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.dataset.experiment = key;
      button.onclick = () => {
        for (const item of tabs.children) item.setAttribute("aria-pressed", String(item === button));
        title.textContent = heading;
        description.textContent = note;
        filter.replaceChildren();
        const groups = group ? distinct(rows.map(group)) : [];
        if (groups.includes("strong")) groups.unshift(...groups.splice(groups.indexOf("strong"), 1));
        for (const id of groups) filter.add(new Option(attacks[id] || names[id] || id, id));
        filter.hidden = !groups.length;
        filter.onchange = () => draw(key, group ? rows.filter(r => group(r) === filter.value) : [...rows]);
        filter.onchange();
      };
      tabs.appendChild(button);
    }
    const initial = tabs.querySelector('[data-experiment="e02"]') || tabs.firstChild;
    if (initial) requestAnimationFrame(() => initial.click());
    return Boolean(tabs.firstChild);
  };
})();
