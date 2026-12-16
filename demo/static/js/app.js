(function () {
  "use strict";

  const params = new URLSearchParams(window.location.search);
  const api = window.LSHApiClient;

  const state = {
    mode: "bands",
    activeView: "search", // "search" | "duplicates" | "experiments"
    k: 10,
    examples: [],
    query: null,
    lastRequest: null,
    searchToken: 0,
    results: [],
    responseMeta: null,
    searchBadge: ["待检索", "neutral"],
    lightboxIndex: -1,
    charts: [],
    duplicates: {
      pairs: [],
      selectedIndex: 0,
      showingSide: "left"
    }
  };

  // DOM 引用
  const el = {
    dupClusterSection: document.getElementById("dupClusterSection"),
    dupClusterMeta: document.getElementById("dupClusterMeta"),
    dupClusterList: document.getElementById("dupClusterList"),
    expCharts: document.getElementById("expCharts"),
    expChartsNote: document.getElementById("expChartsNote"),
    chartE2: document.getElementById("chartE2"),
    chartE3: document.getElementById("chartE3"),
    chartE4: document.getElementById("chartE4"),
    chartE5: document.getElementById("chartE5"),
    chartE11: document.getElementById("chartE11"),
    globalSourceBadge: document.getElementById("globalSourceBadge"),
    searchToolbarActions: document.getElementById("searchToolbarActions"),
    fileInput: document.getElementById("fileInput"),
    toolbarDropzone: document.getElementById("toolbarDropzone"),
    queryDropPanel: document.getElementById("queryDropPanel"),
    queryOriginTag: document.getElementById("queryOriginTag"),
    queryPreviewImg: document.getElementById("queryPreviewImg"),
    queryIdText: document.getElementById("queryIdText"),
    queryTitleText: document.getElementById("queryTitleText"),
    requestIdText: document.getElementById("requestIdText"),
    responseStatusText: document.getElementById("responseStatusText"),
    examplesList: document.getElementById("examplesList"),
    examplesStatus: document.getElementById("examplesStatus"),
    btnRetryExamples: document.getElementById("btnRetryExamples"),
    resultsSummaryText: document.getElementById("resultsSummaryText"),
    resultsSubtleNote: document.getElementById("resultsSubtleNote"),
    probePanel: document.querySelector(".probe-panel"),
    probeSlider: document.getElementById("probeSlider"),
    probeValue: document.getElementById("probeValue"),
    candidateCount: document.getElementById("candidateCount"),
    candidateRate: document.getElementById("candidateRate"),
    recallMetric: document.getElementById("recallMetric"),
    recallValue: document.getElementById("recallValue"),
    stateLoading: document.getElementById("stateLoading"),
    stateError: document.getElementById("stateError"),
    stateEmpty: document.getElementById("stateEmpty"),
    statePending: document.getElementById("statePending"),
    resultsGallery: document.getElementById("resultsGallery"),
    errorHttpBadge: document.getElementById("errorHttpBadge"),
    errorCodeTag: document.getElementById("errorCodeTag"),
    errorMessageText: document.getElementById("errorMessageText"),
    errorRequestIdText: document.getElementById("errorRequestIdText"),
    // Views
    viewSearch: document.getElementById("viewSearch"),
    viewDuplicates: document.getElementById("viewDuplicates"),
    viewExperiments: document.getElementById("viewExperiments"),
    // Duplicates
    dupSourceBadge: document.getElementById("dupSourceBadge"),
    dupLoadingBox: document.getElementById("dupLoadingBox"),
    dupErrorBox: document.getElementById("dupErrorBox"),
    dupErrorText: document.getElementById("dupErrorText"),
    dupEmptyBox: document.getElementById("dupEmptyBox"),
    dupContentLayout: document.getElementById("dupContentLayout"),
    dupPairsList: document.getElementById("dupPairsList"),
    dupViewport: document.getElementById("dupViewport"),
    dupActiveImg: document.getElementById("dupActiveImg"),
    dupActiveRoleBadge: document.getElementById("dupActiveRoleBadge"),
    dupActiveIdBadge: document.getElementById("dupActiveIdBadge"),
    dupPairLabel: document.getElementById("dupPairLabel"),
    dupVariantType: document.getElementById("dupVariantType"),
    dupPairIds: document.getElementById("dupPairIds"),
    dupDistanceMeta: document.getElementById("dupDistanceMeta"),
    btnShowLeft: document.getElementById("btnShowLeft"),
    btnShowRight: document.getElementById("btnShowRight"),
    // Experiments
    expSourceBadge: document.getElementById("expSourceBadge"),
    expLoadingBox: document.getElementById("expLoadingBox"),
    expErrorBox: document.getElementById("expErrorBox"),
    expErrorText: document.getElementById("expErrorText"),
    expEmptyBox: document.getElementById("expEmptyBox"),
    expRunsTableWrap: document.getElementById("expRunsTableWrap"),
    expRunsTbody: document.getElementById("expRunsTbody"),
    // Lightbox
    lightboxModal: document.getElementById("lightboxModal"),
    lightboxBackdrop: document.getElementById("lightboxBackdrop"),
    lightboxRankBadge: document.getElementById("lightboxRankBadge"),
    lightboxTitle: document.getElementById("lightboxTitle"),
    lightboxSourceBadge: document.getElementById("lightboxSourceBadge"),
    lightboxScoreBadge: document.getElementById("lightboxScoreBadge"),
    lightboxImg: document.getElementById("lightboxImg")
  };
  const exampleActions = document.querySelectorAll("[data-try-example]");
  const readViews = {
    duplicates: {
      phase: "idle",
      name: "近重复图对",
      sourceBadge: el.dupSourceBadge,
      loading: el.dupLoadingBox,
      error: el.dupErrorBox,
      errorText: el.dupErrorText,
      empty: el.dupEmptyBox,
      content: el.dupContentLayout,
      fetchData: api.getDuplicates,
      render: renderDuplicatePairs
    },
    experiments: {
      phase: "idle",
      name: "实验记录",
      sourceBadge: el.expSourceBadge,
      loading: el.expLoadingBox,
      error: el.expErrorBox,
      errorText: el.expErrorText,
      empty: el.expEmptyBox,
      content: el.expRunsTableWrap,
      fetchData: api.getExperiments,
      render: renderExperimentRuns
    }
  };

  function formatSourceLabel(source, status) {
    if (status === "algorithm_pending") {
      return `算法待接入 · source=${source}`;
    }
    if (source === "fixture") {
      return "演示结果 · source=fixture";
    }
    if (source === "lsh") {
      return "LSH 检索结果 · source=lsh";
    }
    return `source=${source}`;
  }

  function setGlobalSourceBadge(text, variant = "source") {
    el.globalSourceBadge.textContent = text;
    el.globalSourceBadge.className = `badge badge--${variant}`;
  }

  function setViewSourceBadge(view, text, variant) {
    if (state.activeView === view) setGlobalSourceBadge(text, variant);
  }

  function setSearchBadge(text, variant) {
    state.searchBadge = [text, variant];
    setViewSourceBadge("search", text, variant);
  }

  function updateKButtons() {
    document.querySelectorAll("[data-k]").forEach((btn) => {
      const selected = Number(btn.dataset.k) === state.k;
      btn.classList.toggle("is-active", selected);
      btn.setAttribute("aria-pressed", String(selected));
    });
  }

  function setMode(mode) {
    const angular = mode === "angular";
    state.mode = mode;
    document.querySelectorAll("[data-mode]").forEach(btn => {
      btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode));
    });
    document.getElementById("probeSetting").hidden = angular;
    document.getElementById("scanSetting").hidden = !angular;
    document.getElementById("probeHelp").hidden = angular;
    document.getElementById("scanHelp").hidden = !angular;
    document.getElementById("countLabel").textContent = angular ? "精排图片" : "候选图片";
    document.getElementById("rateLabel").textContent = angular ? "精排比例" : "候选率";
    document.getElementById("modeCaption").textContent =
      angular ? "扫描全库签名后精排" : "合并相邻桶后精排";
    if (state.lastRequest) executeSearch(state.lastRequest);
  }

  function renderProbeMetrics(response) {
    if (!el.probePanel) return;
    const size = Number(el.probePanel.dataset.librarySize);
    const scan = document.getElementById("signatureCount");
    if (scan) scan.textContent = response?.signature_scan?.count.toLocaleString("zh-CN") ?? "—";
    const count = response?.candidate_count;
    const recall = response?.recall_at_100;
    el.candidateCount.textContent = count === undefined ? "—" : count.toLocaleString("zh-CN") + " 张";
    el.candidateRate.textContent = count === undefined || !size ? "—" : (100 * count / size).toFixed(1) + "%";
    el.recallValue.textContent = recall === undefined ? "—" : Math.round(100 * recall) + "%";
    if (response) el.recallMetric.hidden = recall === undefined;
  }

  function hideAllSearchStates() {
    el.stateLoading.hidden = true;
    el.stateError.hidden = true;
    el.stateEmpty.hidden = true;
    el.statePending.hidden = true;
    el.resultsGallery.hidden = true;
  }

  function revokeObjectUrlIfNeeded() {
    if (state.query?.mode === "upload" && state.query.previewUrl) {
      URL.revokeObjectURL(state.query.previewUrl);
    }
  }

  function getActionExample(button) {
    if (!state.examples.length) return undefined;
    if (button.id === "btnTryHitExample" && document.body.classList.contains("live-search")) {
      const current = state.examples.findIndex((ex) => ex.image_id === state.query?.imageId);
      return state.examples[(current + 1) % state.examples.length];
    }
    if (button.dataset.tryExample === "other") {
      return state.examples.find((example) => example.image_id !== state.query?.imageId);
    }
    return state.examples[0];
  }

  function updateExamplesSelection() {
    el.examplesList.querySelectorAll("[data-example-id]").forEach((button) => {
      const selected = button.dataset.exampleId === state.query?.imageId;
      button.classList.toggle("is-selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    exampleActions.forEach((button) => {
      button.hidden = !getActionExample(button);
    });
  }

  function renderExamplesStrip() {
    el.examplesList.innerHTML = "";
    state.examples.forEach((ex) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-card";
      btn.dataset.exampleId = ex.image_id;
      btn.innerHTML = `
        <img class="example-card__thumb" src="${escapeAttr(ex.thumbnail_url)}" alt="${escapeAttr(ex.title || ex.image_id)}" />
        <span class="example-card__id">${escapeHtml(ex.image_id)}</span>
        <span class="example-card__title">${escapeHtml(ex.title || "")}</span>
      `;
      btn.addEventListener("click", () => {
        selectExampleAndSearch(ex);
      });
      el.examplesList.appendChild(btn);
    });
    updateExamplesSelection();
  }

  async function loadExamples() {
    el.examplesStatus.hidden = false;
    el.examplesStatus.textContent = "正在读取样例…";
    el.btnRetryExamples.hidden = true;
    try {
      const data = await api.getExamples();
      state.examples = data.examples;
      renderExamplesStrip();
      el.examplesStatus.hidden = state.examples.length > 0;
      el.examplesStatus.textContent = "服务暂无样例，可以上传图片。";

      const firstExample = state.examples[0];
      if (firstExample && !state.query && state.activeView === "search") {
        selectExampleAndSearch(firstExample);
      }
    } catch (error) {
      el.examplesStatus.textContent = `读取样例失败。${error.message}`;
      el.btnRetryExamples.hidden = false;
    }
  }

  function updateQueryPanelUI() {
    el.queryPreviewImg.hidden = !state.query.previewUrl;
    if (state.query.previewUrl) {
      el.queryPreviewImg.src = state.query.previewUrl;
    } else {
      el.queryPreviewImg.removeAttribute("src");
    }
    el.queryIdText.textContent = state.query.displayLabel;
    const liveLabel = document.getElementById("liveQueryLabel");
    if (liveLabel) liveLabel.textContent = state.query.displayLabel;
    el.queryTitleText.textContent = state.query.title;
    el.queryOriginTag.textContent = state.query.mode === "upload" ? "本地上传图像" : "库内预置样例";
    updateExamplesSelection();
  }

  function showLoadingState() {
    hideAllSearchStates();
    el.stateLoading.hidden = false;
    el.resultsSummaryText.textContent = "正在请求检索接口…";
    el.resultsSubtleNote.textContent = "等待服务端返回有序候选列表";
    el.requestIdText.textContent = "—";
    el.responseStatusText.textContent = "请求处理中 (loading)…";
    setSearchBadge("加载中…", "neutral");
  }

  function renderGalleryResults(results) {
    el.resultsGallery.innerHTML = "";
    el.resultsGallery.classList.toggle("is-single", results.length === 1);

    results.forEach((item, idx) => {
      const card = document.createElement("article");
      card.className = "result-card";
      card.setAttribute("role", "listitem");
      card.tabIndex = 0;

      const hasScore = typeof item.cosine_score === "number" && Number.isFinite(item.cosine_score);
      const scoreHtml = hasScore
        ? `<span class="result-card__score">cos ${item.cosine_score.toFixed(4)}</span>`
        : "";

      card.innerHTML = `
        <div class="result-card__media">
          <span class="result-card__rank">#${escapeHtml(String(item.rank))}</span>
          <img
            class="result-card__img"
            src="${escapeAttr(item.thumbnail_url)}"
            alt="第 ${escapeAttr(String(item.rank))} 名结果 ${escapeAttr(item.image_id)}"
            loading="lazy"
          />
        </div>
        <div class="result-card__footer">
          <span class="result-card__id">${escapeHtml(item.image_id)}</span>
          ${scoreHtml}
        </div>
      `;

      const open = () => openLightbox(idx);
      card.addEventListener("click", open);
      card.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          open();
        }
      });

      el.resultsGallery.appendChild(card);
    });
  }

  async function executeSearch(requestSpec) {
    const token = ++state.searchToken;
    if (el.probeSlider) requestSpec = { ...requestSpec, mode: state.mode,
      m: state.mode === "bands" ? el.probeSlider.valueAsNumber : undefined };
    state.lastRequest = requestSpec;
    state.results = [];
    closeLightbox();

    renderProbeMetrics();
    showLoadingState();

    try {
      const resp = await api.search(requestSpec);

      // 防止旧请求慢响应覆盖最新查询
      if (token !== state.searchToken) return;

      const { results } = resp;
      state.results = results;
      state.responseMeta = resp;
      renderProbeMetrics(resp);

      el.requestIdText.textContent = resp.request_id;
      el.responseStatusText.textContent = `status=${resp.status} · source=${resp.source}`;

      hideAllSearchStates();

      if (resp.status === "algorithm_pending") {
        el.statePending.hidden = false;
        el.resultsSummaryText.textContent = "上传成功 · 真实检索算法待接入";
        el.resultsSubtleNote.textContent = "已保留上传原图";
        setSearchBadge(formatSourceLabel(resp.source, resp.status), "warning");
        return;
      }

      if (results.length === 0) {
        el.stateEmpty.hidden = false;
        el.resultsSummaryText.textContent = "查询已完成 · 0 张匹配图像";
        el.resultsSubtleNote.textContent = `来源：${formatSourceLabel(resp.source, resp.status)}`;
        setSearchBadge(`已查询 · 零匹配（source=${resp.source}）`, "neutral");
        return;
      }

      el.resultsGallery.hidden = false;
      renderGalleryResults(results);
      const sourceText = formatSourceLabel(resp.source, resp.status);
      el.resultsSummaryText.textContent = resp.source === "lsh"
        ? `${results.length} 张相似图片`
        : `返回 ${results.length} 张匹配图像（请求上限 k=${requestSpec.k}）`;
      el.resultsSubtleNote.textContent = resp.source === "lsh"
        ? "按余弦相似度从高到低排列 · 点击图片放大"
        : "点击结果查看完整图像";
      setSearchBadge(sourceText, "source");
    } catch (err) {
      if (token !== state.searchToken) return;

      state.results = [];
      hideAllSearchStates();
      el.stateError.hidden = false;

      const httpStatus = err && err.httpStatus ? err.httpStatus : 0;
      const code = err && err.code ? err.code : "request_failed";
      const reqId = err && err.requestId ? err.requestId : "未收到请求编号";

      el.errorHttpBadge.textContent = httpStatus ? `HTTP ${httpStatus} · 请求失败` : "网络异常 · 请求失败";
      el.errorCodeTag.textContent = code;
      el.errorMessageText.textContent = err && err.message ? err.message : "检索服务异常，请稍后重试。";
      el.errorRequestIdText.textContent = reqId;
      el.requestIdText.textContent = reqId;
      el.responseStatusText.textContent = `error=${code}${httpStatus ? ` (HTTP ${httpStatus})` : ""}`;

      el.resultsSummaryText.textContent = "检索请求失败";
      el.resultsSubtleNote.textContent = "您可按原查询条件重试，或重新选择有效图片";
      setSearchBadge(`请求异常 · ${code}`, "danger");
    }
  }

  function selectExampleAndSearch(example) {
    revokeObjectUrlIfNeeded();
    state.query = {
      mode: "example",
      imageId: example.image_id,
      title: example.title || example.image_id,
      previewUrl: example.thumbnail_url,
      displayLabel: example.image_id
    };
    updateQueryPanelUI();
    executeSearch({ imageId: example.image_id, k: state.k });
  }

  function handleUserFileUpload(file) {
    if (!file) return;
    revokeObjectUrlIfNeeded();
    const blobUrl = file.size > 0 ? URL.createObjectURL(file) : null;

    state.query = {
      mode: "upload",
      title: "本地上传文件",
      previewUrl: blobUrl,
      displayLabel: file.name || "未命名文件"
    };
    updateQueryPanelUI();
    executeSearch({ file, k: state.k });
  }

  // Lightbox 大图查看器
  function openLightbox(index) {
    if (index < 0 || index >= state.results.length) return;
    state.lightboxIndex = index;
    const item = state.results[index];
    el.lightboxRankBadge.textContent = `#${item.rank}`;
    el.lightboxTitle.textContent = item.image_id;
    el.lightboxSourceBadge.textContent = formatSourceLabel(state.responseMeta.source, state.responseMeta.status);
    el.lightboxImg.src = item.thumbnail_url;
    el.lightboxImg.alt = `第 ${item.rank} 名完整图像 ${item.image_id}`;

    if (typeof item.cosine_score === "number" && Number.isFinite(item.cosine_score)) {
      el.lightboxScoreBadge.hidden = false;
      el.lightboxScoreBadge.textContent = `cosine_score=${item.cosine_score.toFixed(4)}`;
    } else {
      el.lightboxScoreBadge.hidden = true;
      el.lightboxScoreBadge.textContent = "";
    }

    el.lightboxModal.hidden = false;
  }

  function stepLightbox(delta) {
    if (state.lightboxIndex < 0 || state.results.length === 0) return;
    const next = (state.lightboxIndex + delta + state.results.length) % state.results.length;
    openLightbox(next);
  }

  function closeLightbox() {
    state.lightboxIndex = -1;
    el.lightboxModal.hidden = true;
  }

  function setReadViewBadge(view, screen, text, variant) {
    screen.badge = [text, variant];
    setViewSourceBadge(view, text, variant);
  }

  async function loadReadView(view, retry = false) {
    const screen = readViews[view];
    if (screen.phase === "loading" || (screen.phase !== "idle" && !retry)) {
      setViewSourceBadge(view, ...screen.badge);
      return;
    }

    screen.phase = "loading";
    setReadViewBadge(view, screen, `正在读取${screen.name}…`, "neutral");
    screen.sourceBadge.hidden = true;
    screen.loading.hidden = false;
    screen.error.hidden = true;
    screen.empty.hidden = true;
    screen.content.hidden = true;

    try {
      const data = await screen.fetchData();
      const hasContent = screen.render(data);
      const sourceName = view === "duplicates" && data.source === "fixture" ? "演示图对" : screen.name;
      const badgeText = `${sourceName} · source=${data.source}`;
      screen.phase = "ready";
      screen.sourceBadge.textContent = badgeText;
      screen.sourceBadge.hidden = ["lsh", "csv"].includes(data.source);
      screen.empty.hidden = hasContent;
      screen.content.hidden = !hasContent;
      setReadViewBadge(view, screen, badgeText, data.source === "none" ? "neutral" : "source");
    } catch (error) {
      screen.phase = "error";
      screen.errorText.textContent = error.message;
      screen.error.hidden = false;
      setReadViewBadge(view, screen, `${screen.name}读取失败`, "danger");
    } finally {
      screen.loading.hidden = true;
    }
  }

  const attackNames = {
    strong: "强变换 · Copydays", crop: "裁剪 · Copydays", jpeg: "压缩 · Copydays",
    control_crop: "中心裁剪 · 本地对照", control_jpeg: "JPEG 压缩 · 本地对照"
  };

  function renderDuplicatePairs({ pairs, geometry_pairs, clusters, clusters_total, threshold, hamming_threshold, algo, tier }) {
    if (Array.isArray(clusters) && clusters.length) {
      state.duplicates = { allPairs: pairs, clusters, clusterId: null };
      renderDuplicateClusters({ clustersTotal: clusters_total, threshold,
                                hammingThreshold: hamming_threshold, algo, tier });
      return displayPairs(pairs);
    }
    const filters = document.getElementById("dupFilters");
    const method = document.getElementById("dupMethod");
    if (geometry_pairs?.length) {
      const baseline = pairs;
      document.getElementById("dupMethodLabel").hidden = false;
      if (!method.onchange && params.get("verify") === "geometry") method.value = "geometry";
      if (method.value === "geometry") pairs = geometry_pairs;
      method.onchange = () => {
        document.getElementById("dupErrors").checked = false;
        renderDuplicatePairs({ pairs: baseline, geometry_pairs });
      };
    }
    const attack = document.getElementById("dupAttack");
    const cluster = document.getElementById("dupCluster");
    const errors = document.getElementById("dupErrors");
    const previous = document.getElementById("dupPrev");
    const next = document.getElementById("dupNext");
    const stage = document.querySelector(".dup-stage");
    filters.hidden = !pairs.length || !pairs.every(pair => pair.cluster_id);
    if (filters.hidden) return displayPairs(pairs);
    pairs = [...pairs].sort((a, b) => Number(b.verified) - Number(a.verified));
    const clusterIds = new Set(pairs.map(p => p.cluster_id));
    const mistakes = pairs.filter(p => p.verified === false).length;
    document.getElementById("dupSubtitle").textContent =
      `${clusterIds.size} 个连通簇 · ${pairs.length} 对图片 · ${mistakes} 对误匹配。点击图片切换原图与变体。`;
    attack.replaceChildren(new Option("全部变换", ""));
    for (const key of new Set(pairs.map(p => p.variant_type))) {
      attack.add(new Option(attackNames[key] || key, key));
    }
    function filterPairs() {
      const groups = new Map();
      for (const pair of pairs) {
        if ((attack.value && pair.variant_type !== attack.value) || (errors.checked && pair.verified)) continue;
        if (!groups.has(pair.cluster_id)) groups.set(pair.cluster_id, []);
        groups.get(pair.cluster_id).push(pair);
      }
      cluster.replaceChildren();
      for (const [id, items] of groups) cluster.add(new Option(`簇 ${id} · ${items.length} 对`, id));
      cluster.disabled = !groups.size;
      function selectCluster() {
        const index = cluster.selectedIndex;
        previous.disabled = index <= 0;
        next.disabled = index >= groups.size - 1;
        document.getElementById("dupPosition").textContent = `${index + 1} / ${groups.size}`;
        stage.hidden = !groups.size;
        displayPairs(groups.get(cluster.value) || []);
        if (!groups.size) el.dupPairsList.textContent = "没有符合筛选条件的图对";
        el.dupPairsList.scrollTop = 0;
      }
      cluster.onchange = selectCluster;
      previous.onclick = () => { cluster.selectedIndex--; selectCluster(); };
      next.onclick = () => { cluster.selectedIndex++; selectCluster(); };
      selectCluster();
    }
    attack.onchange = errors.onchange = filterPairs;
    filterPairs();
    return true;
  }

  function renderDuplicateClusters({ clustersTotal, threshold, hammingThreshold, algo, tier }) {
    const clusters = state.duplicates.clusters;
    const hasClusters = clusters.length > 0;
    el.dupClusterSection.hidden = !hasClusters;
    el.dupClusterList.innerHTML = "";
    if (!hasClusters) return;

    const scope = [];
    if (algo) scope.push(`${algo} / ${tier ?? "—"}`);
    if (threshold !== null && threshold !== undefined) scope.push(`τ≥${threshold}`);
    if (hammingThreshold !== null && hammingThreshold !== undefined) {
      scope.push(`汉明 ≤ ${hammingThreshold}`);
    }
    scope.push(`共 ${clustersTotal ?? clusters.length} 个簇，显示最大的 ${clusters.length} 个`);
    el.dupClusterMeta.textContent = scope.join(" · ");

    const all = document.createElement("button");
    all.type = "button";
    all.className = "dup-cluster-item is-selected";
    all.dataset.clusterId = "";
    all.innerHTML = `<span class="dup-cluster-item__label">全部簇（${clusters.length}）</span>`;
    all.addEventListener("click", () => selectDuplicateCluster(null));
    el.dupClusterList.appendChild(all);

    clusters.forEach((cluster) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "dup-cluster-item";
      btn.dataset.clusterId = cluster.cluster_id;
      const thumbs = cluster.members.slice(0, 4)
        .map((member) => `<img src="${escapeAttr(member.thumbnail_url)}" alt="" />`)
        .join("");
      btn.innerHTML = `
        <span class="dup-cluster-item__thumbs">${thumbs}</span>
        <span class="dup-cluster-item__label">${escapeHtml(cluster.label)}</span>
      `;
      btn.addEventListener("click", () => selectDuplicateCluster(cluster.cluster_id));
      el.dupClusterList.appendChild(btn);
    });
  }

  function selectDuplicateCluster(clusterId) {
    state.duplicates.clusterId = clusterId;
    el.dupClusterList.querySelectorAll("[data-cluster-id]").forEach((button) => {
      const selected = button.dataset.clusterId === (clusterId ?? "");
      button.classList.toggle("is-selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    const all = state.duplicates.allPairs;
    displayPairs(clusterId === null ? all : all.filter(pair => pair.cluster_id === clusterId));
  }

  function displayPairs(pairs) {
    state.duplicates = { ...state.duplicates, pairs, selectedIndex: 0, showingSide: "left" };
    el.dupPairsList.innerHTML = "";
    pairs.forEach(({ pair_id, label, left, right, variant_type }, index) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "dup-pair-item";
      btn.innerHTML = `
        <span class="dup-pair-item__thumbs">
          <img src="${escapeAttr(left.thumbnail_url)}" alt="" />
          <img src="${escapeAttr(right.thumbnail_url)}" alt="" />
        </span>
        <span class="dup-pair-item__label">${escapeHtml(label)} · ${escapeHtml(attackNames[variant_type] || pair_id)}</span>
        <span class="dup-pair-item__type">${escapeHtml(left.image_id)} ↔ ${escapeHtml(right.image_id)}</span>
      `;
      btn.addEventListener("click", () => {
        selectDuplicatePair(index);
      });
      el.dupPairsList.appendChild(btn);
    });
    if (pairs.length > 0) selectDuplicatePair(0);
    return pairs.length > 0;
  }

  function selectDuplicatePair(index) {
    state.duplicates.selectedIndex = index;
    state.duplicates.showingSide = "left";
    Array.from(el.dupPairsList.children).forEach((button, buttonIndex) => {
      button.classList.toggle("is-selected", buttonIndex === index);
      button.setAttribute("aria-pressed", String(buttonIndex === index));
    });
    renderActiveDuplicatePair();
  }

  function renderActiveDuplicatePair() {
    const pair = state.duplicates.pairs[state.duplicates.selectedIndex];
    if (!pair) return;

    const { left, right } = pair;
    const isLeft = state.duplicates.showingSide === "left";
    const current = isLeft ? left : right;

    const role = pair.score != null ? "图 A" : pair.verified === false ? "候选图" : "原图";
    const rightRole = pair.score != null ? "图 B" : "变体";
    el.btnShowLeft.textContent = `${role}（${left.image_id}）`;
    el.btnShowRight.textContent = `${rightRole}（${right.image_id}）`;
    el.btnShowLeft.classList.toggle("is-active", isLeft);
    el.btnShowRight.classList.toggle("is-active", !isLeft);
    el.btnShowLeft.setAttribute("aria-pressed", String(isLeft));
    el.btnShowRight.setAttribute("aria-pressed", String(!isLeft));

    el.dupActiveImg.src = current.thumbnail_url;
    el.dupActiveImg.alt = current.title;
    el.dupActiveRoleBadge.textContent = `${isLeft ? role : rightRole} · ${current.title}`;
    el.dupActiveIdBadge.textContent = current.image_id;

    el.dupPairLabel.textContent = `${pair.pair_id} · ${pair.label}`;
    el.dupVariantType.textContent = attackNames[pair.variant_type] || pair.variant_type;
    document.getElementById("dupMatchRow").hidden = !pair.method;
    const geometric = Number.isInteger(pair.support);
    document.getElementById("dupMatch").previousElementSibling.textContent = geometric
      ? "几何一致图块 · 第一名 / 次名" : "命中方式 · 余弦相似度 / 阈值";
    if (geometric) {
      document.getElementById("dupMatch").textContent =
        `${pair.support} / ${pair.runner}（至少 ${pair.min_support} 个，且 ≥ 次名的 ${pair.margin} 倍）`;
    } else if (pair.method) {
      document.getElementById("dupMatch").textContent =
        `${pair.method} · ${pair.cosine_score.toFixed(4)} / ${pair.cosine_threshold.toFixed(2)}`;
    }
    el.dupPairIds.previousElementSibling.textContent = role + " ↔ " + rightRole;
    el.dupPairIds.textContent = `${left.image_id}（${left.title}） ↔ ${right.image_id}（${right.title}）`;
    el.dupDistanceMeta.previousElementSibling.textContent = geometric
      ? "汉明距离 / 余弦相似度" : "汉明距离 / 阈值";
    el.dupDistanceMeta.textContent = geometric
      ? `${pair.hamming_distance} / ${pair.cosine_score.toFixed(4)}`
      : `${pair.hamming_distance ?? "未计算"} / ${pair.threshold ?? "未计算"}`;
  }

  function toggleDuplicateSide(targetSide = null) {
    if (!state.duplicates.pairs.length) return;
    state.duplicates.showingSide =
      targetSide || (state.duplicates.showingSide === "left" ? "right" : "left");
    renderActiveDuplicatePair();
  }

  const CHART_COLORS = ["#2f6feb", "#e8590c", "#2f9e44", "#ae3ec9", "#f08c00", "#0c8599"];

  function numeric(value) {
    if (value === "" || value === null || value === undefined) return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  // 按**列名**选表，而不是按文件名前缀猜：results 目录里同一族往往有两三张表
  // （e05_parallelism_s.csv 与 e05_cpu_probe.csv 都以 e05_ 开头），按前缀取第一个
  // 会拿到没有 speedup/efficiency 列的那张，图会静默画空。`prefer` 只用来在同样
  // 满足列名要求的表里挑更合适的一张。
  function findRun(runs, required, prefer = []) {
    const candidates = runs.filter((run) =>
      Array.isArray(run.data) && run.data.length > 0 &&
      Array.isArray(run.fields) && required.every((name) => run.fields.includes(name)));
    if (candidates.length === 0) return null;
    for (const prefix of prefer) {
      const hit = candidates.find((run) => run.run_id === prefix ||
        String(run.run_id).startsWith(`${prefix}_`));
      if (hit) return hit;
    }
    return candidates[0];
  }

  function rowsOf(runs, required, prefer) {
    const run = findRun(runs, required, prefer);
    return run ? run.data : [];
  }

  function disposeCharts() {
    state.charts.forEach((chart) => chart.dispose());
    state.charts = [];
    [el.chartE2, el.chartE3, el.chartE4, el.chartE5, el.chartE11].forEach((node) => {
      if (node) node.innerHTML = "";
    });
  }

  function drawChart(node, option, drawn) {
    if (!node || !drawn) return;
    const chart = window.echarts.init(node, null, { renderer: "canvas" });
    chart.setOption(option);
    state.charts.push(chart);
  }

  function lineSeries(name, data, colorIndex = 0, extra = {}) {
    return {
      name,
      type: "line",
      smooth: false,
      showSymbol: true,
      symbolSize: 6,
      data,
      lineStyle: { width: 2 },
      itemStyle: { color: CHART_COLORS[colorIndex % CHART_COLORS.length] },
      ...extra
    };
  }

  // 数值 x 轴的折线：每个系列只带自己的 [x, y] 点对。
  // 不能把多组点塞进一条共享分类轴：两个族扫的网格不同（E11 的 simhash 是
  // 0.75/0.80/0.85/0.90，mih 是 0.875/0.90625/0.9375），共用分类轴会在别人
  // 的格子上写出 null，ECharts 便就地断线，看起来像“缺测”，其实每条线只是
  // 没在那个 τ 上测过。按各自的点连线既不断，也不会把两组数据接在一起。
  function xySeries(name, points, colorIndex = 0, extra = {}) {
    return lineSeries(name, points, colorIndex, extra);
  }

  function pointsOf(groupRows, xField, yField) {
    return groupRows
      .map((row) => [numeric(row[xField]), numeric(row[yField])])
      .filter(([x, y]) => x !== null && y !== null)
      .sort((left, right) => left[0] - right[0]);
  }

  function baseOption(xLabels, series, yAxisExtra = {}) {
    return {
      grid: { left: 56, right: 56, top: 48, bottom: 44 },
      tooltip: { trigger: "axis" },
      legend: { top: 8, type: "scroll" },
      xAxis: { type: "category", data: xLabels, boundaryGap: false, name: "配置 / 规模 / 分区数" },
      yAxis: { type: "value", ...yAxisExtra },
      series
    };
  }

  function drawE2(runs) {
    const measured = rowsOf(runs, ["b", "r", "m", "recall", "cand_rate"], ["e02_measured"]);
    const theory = rowsOf(runs, ["b", "r", "R_hat", "C_hat"], ["params_grid"]);
    if (!measured.length || !theory.length) return false;
    const theoryByKey = new Map(theory.map((row) => [`${row.b},${row.r}`, row]));
    const rows = measured.filter((row) => String(row.m) === "0");
    if (!rows.length) return false;
    const labels = rows.map((row) => `(${row.b},${row.r})`);
    const recallMeasured = rows.map((row) => numeric(row.recall));
    const candMeasured = rows.map((row) => numeric(row.cand_rate));
    const recallTheory = rows.map((row) => numeric(theoryByKey.get(`${row.b},${row.r}`)?.R_hat));
    const candTheory = rows.map((row) => numeric(theoryByKey.get(`${row.b},${row.r}`)?.C_hat));
    drawChart(el.chartE2, baseOption(labels, [
      lineSeries("实测召回率（recall）", recallMeasured, 0),
      lineSeries("理论召回率 R̂", recallTheory, 0, { lineStyle: { width: 2, type: "dashed" } }),
      lineSeries("实测候选率", candMeasured, 1),
      lineSeries("理论候选率 Ĉ", candTheory, 1, { lineStyle: { width: 2, type: "dashed" } })
    ], { min: 0, max: 1, name: "比例" }), true);
    return true;
  }

  function drawE3(runs) {
    const rows = rowsOf(runs, ["b", "r", "m", "brute_map", "lsh_map"], ["e03"]);
    if (!rows.length) return false;
    const labels = rows.map((row) => `${row.b}/${row.r}/m${row.m}`);
    const brute = rows.map((row) => numeric(row.brute_map));
    const lsh = rows.map((row) => numeric(row.lsh_map));
    drawChart(el.chartE3, baseOption(labels, [
      lineSeries("暴力余弦 mAP", brute, 2, { lineStyle: { width: 2, type: "dashed" } }),
      lineSeries("LSH 重排 mAP", lsh, 0)
    ], { min: 0.84, max: 0.88, name: "mAP" }), true);
    return true;
  }

  function drawE4(runs) {
    const rows = rowsOf(runs, ["label", "median_s", "shuffle_read_bytes"], ["e04_scale"]);
    if (!rows.length) return false;
    const labels = rows.map((row) => row.label ?? String(row.records));
    const seconds = rows.map((row) => numeric(row.median_s));
    const shuffleMb = rows.map((row) => {
      const bytes = numeric(row.shuffle_read_bytes);
      return bytes === null ? null : Number((bytes / 1e6).toFixed(2));
    });
    drawChart(el.chartE4, {
      ...baseOption(labels, [
        lineSeries("建索引耗时中位数（s）", seconds, 0),
        lineSeries("Shuffle 读取（MB）", shuffleMb, 1, { yAxisIndex: 1 })
      ], { name: "秒" }),
      yAxis: [
        { type: "value", name: "秒" },
        { type: "value", name: "MB" }
      ],
      xAxis: { type: "category", data: labels, boundaryGap: false, name: "规模档位" }
    }, true);
    return true;
  }

  function drawE5(runs) {
    const rows = rowsOf(
      runs,
      ["algo", "workers", "partitions", "speedup", "efficiency"],
      ["e05_parallelism"],
    );
    if (!rows.length) return false;
    const groups = new Map();
    rows.forEach((row) => {
      const key = `${row.algo} · ${row.workers} worker`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    });
    const series = [];
    [...groups.entries()].forEach(([name, groupRows], index) => {
      series.push(xySeries(`${name} 加速比`, pointsOf(groupRows, "partitions", "speedup"), index));
      series.push(xySeries(`${name} 并行效率`,
        pointsOf(groupRows, "partitions", "efficiency"), index,
        { lineStyle: { width: 2, type: "dashed" } }));
    });
    drawChart(el.chartE5, {
      grid: { left: 56, right: 56, top: 48, bottom: 44 },
      tooltip: { trigger: "axis" },
      legend: { top: 8, type: "scroll" },
      xAxis: { type: "value", name: "分区数 P", min: 0, axisLabel: { formatter: "P={value}" } },
      yAxis: { type: "value", min: 0, name: "加速比 / 效率" },
      series
    }, true);
    return true;
  }

  function drawE11(runs) {
    const rows = rowsOf(
      runs, ["algo", "threshold", "purity_multi", "iterations"], ["e11_cc"],
    );
    if (!rows.length) return false;
    const grouped = new Map();
    rows.forEach((row) => {
      if (!grouped.has(row.algo)) grouped.set(row.algo, []);
      grouped.get(row.algo).push(row);
    });
    const series = [];
    [...grouped.entries()].forEach(([algo, groupRows], index) => {
      series.push(xySeries(`${algo} 簇纯度`,
        pointsOf(groupRows, "threshold", "purity_multi"), index));
      series.push(xySeries(`${algo} 迭代轮数`,
        pointsOf(groupRows, "threshold", "iterations"), index, { yAxisIndex: 1 }));
    });
    drawChart(el.chartE11, {
      grid: { left: 56, right: 72, top: 48, bottom: 44 },
      tooltip: { trigger: "axis" },
      legend: { top: 8, type: "scroll" },
      xAxis: { type: "value", name: "相似度阈值 τ", scale: true },
      yAxis: [
        { type: "value", min: 0, max: 1, name: "纯度" },
        { type: "value", name: "轮数" }
      ],
      series
    }, true);
    return true;
  }

  function renderExperimentCharts(runs) {
    disposeCharts();
    el.expCharts.hidden = false;
    if (!window.echarts) {
      el.expChartsNote.textContent =
        "ECharts 未加载（/static/js/vendor/echarts.min.js 缺失），下方表格数据仍然可用。";
      el.expChartsNote.hidden = false;
      return;
    }
    const drawn = [
      drawE2(runs), drawE3(runs), drawE4(runs), drawE5(runs), drawE11(runs)
    ].filter(Boolean).length;
    el.expChartsNote.hidden = drawn > 0;
    el.expChartsNote.textContent = drawn > 0 ? "" : "没有可绘制的曲线（results 目录里还没有对应 CSV）。";
    el.expCharts.hidden = drawn === 0;
  }

  function renderExperimentRuns({ runs, source }) {
    if (source === "results") {
      requestAnimationFrame(() => renderExperimentCharts(runs));
    }
    if (source === "csv" && runs.length) return window.renderDashboard(runs);
    el.expRunsTbody.innerHTML = runs.map(({ run_id, name, tier, status }) => `
      <tr>
        <td>${escapeHtml(run_id ?? "—")}</td>
        <td>${escapeHtml(name ?? "—")}</td>
        <td>${escapeHtml(tier ?? "—")}</td>
        <td>${escapeHtml(status ?? "—")}</td>
      </tr>`).join("");
    return runs.length > 0;
  }

  // 顶层视图切换
  function switchView(viewName) {
    state.activeView = viewName;
    const url = new URL(window.location.href);
    if (viewName === "search") {
      url.searchParams.delete("view");
    } else {
      url.searchParams.set("view", viewName);
    }
    if (url.href !== window.location.href) history.replaceState(history.state, "", url);

    document.querySelectorAll("[data-view-tab]").forEach((tab) => {
      const active = tab.dataset.viewTab === viewName;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });

    el.viewSearch.hidden = viewName !== "search";
    el.viewDuplicates.hidden = viewName !== "duplicates";
    el.viewExperiments.hidden = viewName !== "experiments";
    el.searchToolbarActions.hidden = viewName !== "search";

    if (viewName !== "search") {
      loadReadView(viewName);
    } else {
      setGlobalSourceBadge(...state.searchBadge);
    }
  }

  function bindDragAndDrop(targetEl) {
    ["dragenter", "dragover"].forEach((evtName) => {
      targetEl.addEventListener(evtName, (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        targetEl.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      targetEl.addEventListener(evtName, (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        targetEl.classList.remove("is-dragover");
      });
    });
    targetEl.addEventListener("drop", (ev) => {
      const files = ev.dataTransfer && ev.dataTransfer.files;
      if (files && files.length > 0) {
        if (state.activeView !== "search") switchView("search");
        handleUserFileUpload(files[0]);
      }
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeAttr(str) {
    return escapeHtml(str).replace(/'/g, "&#39;");
  }

  function init() {
    window.addEventListener("resize", () => state.charts.forEach(chart => chart.resize()));
    const initialK = Number(params.get("k"));
    if ([1, 5, 10].includes(initialK)) state.k = initialK;
    updateKButtons();

    if (document.getElementById("scanSetting")) {
      document.querySelectorAll("[data-mode]").forEach(btn => btn.addEventListener("click", () => {
        if (btn.dataset.mode !== state.mode) setMode(btn.dataset.mode);
      }));
      if (params.get("mode") === "angular") setMode("angular");
    }

    if (el.probeSlider) {
      el.probeSlider.value = el.probeSlider.defaultValue;
      el.probeSlider.addEventListener("input", () => {
        el.probeValue.textContent = "m = " + el.probeSlider.value;
        if (state.lastRequest) executeSearch(state.lastRequest);
      });
    }

    // 绑定视图切换
    document.querySelectorAll("[data-view-tab]").forEach((tab) => {
      tab.addEventListener("click", () => switchView(tab.dataset.viewTab));
    });

    // 绑定 k 选择器（1 / 5 / 10）
    document.querySelectorAll("[data-k]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextK = Number(btn.dataset.k);
        if (!nextK || nextK === state.k) return;
        state.k = nextK;
        updateKButtons();
        if (state.lastRequest) {
          executeSearch({ ...state.lastRequest, k: nextK });
        }
      });
    });

    // 绑定文件选择与拖拽
    el.queryPreviewImg.addEventListener("error", () => {
      el.queryPreviewImg.hidden = true;
    });
    el.queryPreviewImg.addEventListener("load", () => {
      el.queryPreviewImg.hidden = !state.query?.previewUrl;
    });
    el.fileInput.addEventListener("change", () => {
      if (el.fileInput.files && el.fileInput.files[0]) {
        handleUserFileUpload(el.fileInput.files[0]);
        el.fileInput.value = "";
      }
    });
    document.getElementById("btnReselectFile").addEventListener("click", () => el.fileInput.click());
    document.getElementById("btnErrorPickFile").addEventListener("click", () => el.fileInput.click());
    document.getElementById("btnEmptyPickFile").addEventListener("click", () => el.fileInput.click());
    document.getElementById("btnPendingPickAnother").addEventListener("click", () => el.fileInput.click());

    bindDragAndDrop(el.toolbarDropzone);
    bindDragAndDrop(el.queryDropPanel);

    exampleActions.forEach((button) => {
      button.addEventListener("click", () => {
        const example = getActionExample(button);
        if (example) selectExampleAndSearch(example);
      });
    });
    el.btnRetryExamples.addEventListener("click", loadExamples);

    document.getElementById("btnRetrySearch").addEventListener("click", () => {
      if (state.lastRequest) {
        executeSearch(state.lastRequest);
      }
    });

    // 去重页交互（left ↔ right 同位置切换）
    el.btnShowLeft.addEventListener("click", () => toggleDuplicateSide("left"));
    el.btnShowRight.addEventListener("click", () => toggleDuplicateSide("right"));
    document.getElementById("btnFlipInPlace").addEventListener("click", () => toggleDuplicateSide());
    el.dupViewport.addEventListener("click", () => toggleDuplicateSide());
    document.getElementById("btnRetryDuplicates").addEventListener("click", () => loadReadView("duplicates", true));
    document.getElementById("btnRetryExperiments").addEventListener("click", () => loadReadView("experiments", true));

    // Lightbox 交互
    document.getElementById("btnLightboxClose").addEventListener("click", closeLightbox);
    el.lightboxBackdrop.addEventListener("click", closeLightbox);
    document.getElementById("btnLightboxPrev").addEventListener("click", () => stepLightbox(-1));
    document.getElementById("btnLightboxNext").addEventListener("click", () => stepLightbox(1));

    document.addEventListener("keydown", (ev) => {
      if (!el.lightboxModal.hidden) {
        if (ev.key === "Escape") closeLightbox();
        if (ev.key === "ArrowLeft") stepLightbox(-1);
        if (ev.key === "ArrowRight") stepLightbox(1);
        return;
      }
      if (state.activeView === "duplicates" && ev.key === " " && document.activeElement === document.body) {
        ev.preventDefault();
        toggleDuplicateSide();
      }
    });

    const initialView = params.get("view");
    if (initialView === "duplicates" || initialView === "experiments") {
      switchView(initialView);
    }
    loadExamples();
  }

  init();
})();
