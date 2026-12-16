(function (global) {
  "use strict";

  class ApiRequestError extends Error {
    constructor(message, { httpStatus = 0, code = "network_error", requestId = null } = {}) {
      super(message);
      this.name = "ApiRequestError";
      this.httpStatus = httpStatus;
      this.code = code;
      this.requestId = requestId;
    }
  }

  function isNonemptyString(value) {
    return typeof value === "string" && value.trim() !== "";
  }

  function isComparisonImage(image) {
    return image && [image.image_id, image.title, image.thumbnail_url].every(isNonemptyString);
  }

  function isOptionalMetric(value) {
    return value === null || Number.isFinite(value);
  }

  function isDuplicatePair(pair) {
    return pair && [pair.pair_id, pair.label, pair.variant_type].every(isNonemptyString) &&
      isComparisonImage(pair.left) && isComparisonImage(pair.right) &&
      isOptionalMetric(pair.hamming_distance) && isOptionalMetric(pair.threshold);
  }

  // C-6: optional cluster list. Absent on the fixture response, so the fixture
  // contract (demo/fixtures/duplicates.json) stays exactly as frozen.
  function isOptionalClusterList(clusters) {
    return clusters === undefined || (Array.isArray(clusters) && clusters.every((cluster) =>
      cluster && [cluster.cluster_id, cluster.label].every(isNonemptyString) &&
      Number.isInteger(cluster.size) && cluster.size >= 2 &&
      Array.isArray(cluster.members) && cluster.members.every(isComparisonImage)));
  }

  // C-6: optional candidate count -- present only for providers that retrieve.
  function isOptionalCandidateCount(value) {
    return value === undefined || (Number.isInteger(value) && value >= 0);
  }

  async function requestJson(url, options, validate = () => true) {
    let response;
    try {
      response = await fetch(url, { headers: { Accept: "application/json" }, ...options });
    } catch {
      throw new ApiRequestError("无法连接服务，请检查连接后重试。");
    }

    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new ApiRequestError(`服务端未返回有效 JSON（HTTP ${response.status}）。`, {
        httpStatus: response.status,
        code: "invalid_response"
      });
    }

    const requestId = payload?.request_id;
    if (!response.ok) {
      throw new ApiRequestError(payload?.error?.message || `请求失败（HTTP ${response.status}）。`, {
        httpStatus: response.status,
        code: payload?.error?.code || `http_${response.status}`,
        requestId
      });
    }
    if (!payload || typeof payload !== "object" || Array.isArray(payload) || !validate(payload)) {
      throw new ApiRequestError("服务返回的响应不符合接口契约，请重试。", {
        httpStatus: response.status,
        code: "invalid_response",
        requestId
      });
    }
    return payload;
  }

  global.LSHApiClient = Object.freeze({
    getExamples() {
      return requestJson("/api/examples", {}, (payload) =>
        Array.isArray(payload.examples) && payload.examples.every((example) =>
          typeof example?.image_id === "string" && example.image_id &&
          typeof example.thumbnail_url === "string" && example.thumbnail_url));
    },

    search({ imageId, file, k, m }) {
      const body = new FormData();
      if (file) {
        body.append("image", file);
      } else {
        body.append("image_id", imageId);
      }
      body.append("k", String(k));
      // C-6 multi-probe. Only sent when the caller picked one, so pre-C-6 requests
      // (and the frozen smoke evidence) keep the exact same form fields.
      if (Number.isInteger(m)) {
        body.append("m", String(m));
      }
      return requestJson("/api/search", { method: "POST", body }, (payload) =>
        typeof payload.request_id === "string" && payload.request_id &&
        ["ready", "algorithm_pending"].includes(payload.status) &&
        typeof payload.source === "string" && payload.source && Array.isArray(payload.results) &&
        isOptionalCandidateCount(payload.candidate_count));
    },

    getDuplicates() {
      return requestJson("/api/duplicates", { cache: "no-store" }, (payload) =>
        isNonemptyString(payload.source) && Array.isArray(payload.pairs) &&
        payload.pairs.every(isDuplicatePair) && isOptionalClusterList(payload.clusters));
    },

    getExperiments() {
      return requestJson("/api/experiments", { cache: "no-store" }, (payload) =>
        isNonemptyString(payload.source) && Array.isArray(payload.runs) &&
        (payload.source !== "none" || payload.runs.length === 0) &&
        payload.runs.every((run) => run && typeof run === "object" && !Array.isArray(run)));
    }
  });
})(window);
