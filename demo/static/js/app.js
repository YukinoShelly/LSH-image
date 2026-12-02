(function () {
  "use strict";

  const params = new URLSearchParams(window.location.search);
  const api = window.LSHApiClient;

  const state = {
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
    duplicates: {
      pairs: [],
      selectedIndex: 0,
      showingSide: "left"
    }
  };

  // DOM 引用
  const el = {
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
    state.lastRequest = requestSpec;
    state.results = [];
    closeLightbox();

    showLoadingState();

    try {
      const resp = await api.search(requestSpec);

      // 防止旧请求慢响应覆盖最新查询
      if (token !== state.searchToken) return;

      const { results } = resp;
      state.results = results;
      state.responseMeta = resp;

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
      el.resultsSummaryText.textContent = `返回 ${results.length} 张匹配图像（请求上限 k=${requestSpec.k}）`;
      el.resultsSubtleNote.textContent = "点击结果查看完整图像";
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
      screen.sourceBadge.hidden = false;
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

  function renderDuplicatePairs({ pairs }) {
    state.duplicates = { pairs, selectedIndex: 0, showingSide: "left" };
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
        <span class="dup-pair-item__label">${escapeHtml(label)} · ${escapeHtml(pair_id)}</span>
        <span class="dup-pair-item__type">${escapeHtml(left.image_id)} ↔ ${escapeHtml(right.image_id)} (${escapeHtml(variant_type)})</span>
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

    el.btnShowLeft.textContent = `原图（${left.image_id}）`;
    el.btnShowRight.textContent = `变体（${right.image_id}）`;
    el.btnShowLeft.classList.toggle("is-active", isLeft);
    el.btnShowRight.classList.toggle("is-active", !isLeft);
    el.btnShowLeft.setAttribute("aria-pressed", String(isLeft));
    el.btnShowRight.setAttribute("aria-pressed", String(!isLeft));

    el.dupActiveImg.src = current.thumbnail_url;
    el.dupActiveImg.alt = current.title;
    el.dupActiveRoleBadge.textContent = `${isLeft ? "原图" : "变体"} · ${current.title}`;
    el.dupActiveIdBadge.textContent = current.image_id;

    el.dupPairLabel.textContent = `${pair.pair_id} · ${pair.label}`;
    el.dupVariantType.textContent = pair.variant_type;
    el.dupPairIds.textContent = `${left.image_id}（${left.title}） ↔ ${right.image_id}（${right.title}）`;
    el.dupDistanceMeta.textContent = `${pair.hamming_distance ?? "未计算"} / ${pair.threshold ?? "未计算"}`;
  }

  function toggleDuplicateSide(targetSide = null) {
    if (!state.duplicates.pairs.length) return;
    state.duplicates.showingSide =
      targetSide || (state.duplicates.showingSide === "left" ? "right" : "left");
    renderActiveDuplicatePair();
  }

  function renderExperimentRuns({ runs }) {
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
    const initialK = Number(params.get("k"));
    if ([1, 5, 10].includes(initialK)) state.k = initialK;
    updateKButtons();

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
