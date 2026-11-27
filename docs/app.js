/* ==========================================================================
   SteamPulse ML — Client-Side Static Recommendation & Explainability Engine
   Runs 100% statically on GitHub Pages (zero backend required)
   ========================================================================== */

(() => {
  "use strict";

  // Tuple column indices inside catalog.json -> games[idx]
  const C = {
    APPID: 0,
    NAME: 1,
    YEAR: 2,
    PRICE: 3,      // pence/cents (integer, e.g., 1999 = £19.99)
    POS: 4,
    NEG: 5,
    QUAL: 6,       // Bayesian SteamDB quality 0..1000
    OWNERS: 7,
    PLATS: 8,      // bitmask: 1=Win, 2=Mac, 4=Linux
    DEVS: 9,
    PUBS: 10,
    GENRES: 11,
    CATS: 12,
    TAGS: 13,
  };

  const WEIGHT_PRESETS = {
    default: { tags: 42, story: 26, type: 14, dev: 10, meta: 8 },
    story:   { tags: 20, story: 55, type: 12, dev: 8,  meta: 5 },
    tags:    { tags: 68, story: 12, type: 12, dev: 3,  meta: 5 },
    studio:  { tags: 25, story: 15, type: 10, dev: 45, meta: 5 },
  };

  // Application State
  const state = {
    catalog: null,
    featuredIndices: [],
    modelStats: null,
    searchNamesLower: [],
    appidToIdx: new Map(),
    shardCache: new Map(),
    selectedIndices: [],       // 1..3 seed game indices (supports Blend Mode!)
    mode: "balanced",          // "balanced" | "gems" | "pure"
    weights: { ...WEIGHT_PRESETS.default },
    filters: {
      price: "any",
      platform: 0,
      minRating: 0,
      diffDev: false,
    },
    starterGenre: "all",
    dropdownItems: [],
    dropdownActive: -1,
    analyticsRendered: false,
  };

  // DOM References
  const $ = (sel) => document.querySelector(sel);
  const els = {
    catalogStatus: $("#catalog-status"),
    searchInput: $("#game-search"),
    searchClear: $("#search-clear"),
    searchKbd: $(".search-kbd"),
    searchDropdown: $("#search-dropdown"),
    btnRandom: $("#btn-random"),
    starterSection: $("#starter-section"),
    starterGrid: $("#starter-grid"),
    starterPills: $("#starter-genre-pills"),
    resultsWorkspace: $("#results-workspace"),
    seedPanel: $("#seed-panel"),
    recsGrid: $("#recs-grid"),
    recsEmpty: $("#recs-empty"),
    resultsCounter: $("#results-counter"),
    toggleWeightsBtn: $("#toggle-weights-btn"),
    weightsDrawer: $("#weights-drawer"),
    btnBackFeatured: $("#btn-back-featured"),
    btnResetFilters: $("#btn-reset-filters"),
    filterPrice: $("#filter-price"),
    filterPlatform: $("#filter-platform"),
    filterRating: $("#filter-rating"),
    filterDiffDev: $("#filter-diff-dev"),
    viewRecommender: $("#view-recommender"),
    viewAnalytics: $("#view-analytics"),
    brandHome: $("#brand-home"),
  };

  // -------------------------------------------------------------------------
  // Formatting & Steam CDN Helpers
  // -------------------------------------------------------------------------
  function headerImgUrl(appid) {
    return `https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/${appid}/header.jpg`;
  }

  function fallbackImgUrl(appid) {
    return `https://cdn.akamai.steamstatic.com/steam/apps/${appid}/header.jpg`;
  }

  function svgFallbackDataUrl(title) {
    const safe = escapeHtml((title || "Steam").slice(0, 24));
    const svg = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 460 215'><defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'><stop offset='0%' stop-color='#152438'/><stop offset='100%' stop-color='#0b111a'/></linearGradient></defs><rect width='460' height='215' fill='url(#g)'/><text x='50%' y='52%' dominant-baseline='middle' text-anchor='middle' fill='#66c0f4' font-family='sans-serif' font-weight='700' font-size='22'>${safe}</text></svg>`;
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  }

  window.__steamImgErr = function (img, appid, title) {
    if (!img.dataset.triedFallback) {
      img.dataset.triedFallback = "1";
      img.src = fallbackImgUrl(appid);
    } else {
      img.onerror = null;
      img.src = svgFallbackDataUrl(title);
    }
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatPrice(cents) {
    if (!cents || cents <= 0) return "Grátis";
    return `£${(cents / 100).toFixed(2)}`;
  }

  function formatNumber(n) {
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(n >= 10_000 ? 0 : 1)}k`;
    return String(n);
  }

  function rawPositivePct(g) {
    const total = g[C.POS] + g[C.NEG];
    if (total <= 0) return 0;
    return Math.round((g[C.POS] / total) * 100);
  }

  function ratingClass(pct) {
    if (pct >= 75) return "rating-pos";
    if (pct >= 55) return "rating-mix";
    return "rating-neg";
  }

  function platformLabel(mask) {
    const out = [];
    if (mask & 1) out.push("Win");
    if (mask & 2) out.push("Mac");
    if (mask & 4) out.push("Linux");
    return out.join(" · ");
  }

  function gameDevs(g) {
    return g[C.DEVS].map((id) => state.catalog.devs[id]).filter(Boolean);
  }

  function gameGenres(g) {
    return g[C.GENRES].map((id) => state.catalog.genres[id]).filter(Boolean);
  }

  function gameTags(g) {
    return g[C.TAGS].map((id) => state.catalog.tags[id]).filter(Boolean);
  }

  function popScore(g) {
    const total = g[C.POS] + g[C.NEG];
    return Math.min(1.0, Math.log1p(total) / Math.log1p(50000));
  }

  // -------------------------------------------------------------------------
  // Data Loading (Catalog + On-Demand Shards)
  // -------------------------------------------------------------------------
  async function loadInitialData() {
    try {
      const [catRes, featRes] = await Promise.all([
        fetch("./data/catalog.json"),
        fetch("./data/featured.json"),
      ]);
      if (!catRes.ok) throw new Error(`HTTP ${catRes.status}`);
      state.catalog = await catRes.json();
      const featData = featRes.ok ? await featRes.json() : { featured_indices: [] };
      state.featuredIndices = featData.featured_indices || [];

      const games = state.catalog.games;
      state.searchNamesLower = new Array(games.length);
      for (let i = 0; i < games.length; i++) {
        state.searchNamesLower[i] = games[i][C.NAME].toLowerCase();
        state.appidToIdx.set(games[i][C.APPID], i);
      }

      els.catalogStatus.textContent = `${games.length.toLocaleString("pt-BR")} jogos indexados`;
      renderStarterGrid();
      handleInitialHash();
    } catch (err) {
      console.error("Erro ao carregar catálogo:", err);
      els.catalogStatus.textContent = "Erro ao carregar dados";
      els.starterGrid.innerHTML = `<div class="empty-state">Não foi possível carregar <code>./data/catalog.json</code>. Sirva a pasta <code>docs/</code> via servidor HTTP ou GitHub Pages.</div>`;
    }
  }

  async function fetchGameShardData(gameIdx) {
    const shardId = gameIdx % state.catalog.shards;
    if (!state.shardCache.has(shardId)) {
      const padded = String(shardId).padStart(2, "0");
      const res = await fetch(`./data/shards/shard_${padded}.json`);
      if (!res.ok) throw new Error(`Shard ${padded} failed (${res.status})`);
      const data = await res.json();
      state.shardCache.set(shardId, data);
    }
    return state.shardCache.get(shardId)[String(gameIdx)];
  }

  async function loadAnalyticsData() {
    if (state.modelStats) return state.modelStats;
    const res = await fetch("./data/model_stats.json");
    if (!res.ok) throw new Error(`model_stats.json HTTP ${res.status}`);
    state.modelStats = await res.json();
    return state.modelStats;
  }

  // -------------------------------------------------------------------------
  // Fast Ranked Fuzzy Search Across All 26,837 Games
  // -------------------------------------------------------------------------
  function searchCatalog(rawQuery, limit = 10) {
    const q = rawQuery.trim().toLowerCase();
    if (!q || !state.catalog) return [];
    const tokens = q.split(/\s+/).filter(Boolean);
    const games = state.catalog.games;
    const names = state.searchNamesLower;
    const matches = [];

    for (let i = 0; i < games.length; i++) {
      const nm = names[i];
      let ok = true;
      for (let t = 0; t < tokens.length; t++) {
        if (nm.indexOf(tokens[t]) === -1) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;

      const g = games[i];
      const total = g[C.POS] + g[C.NEG];
      let rankScore = Math.log1p(total) * 1.4;
      if (nm === q) rankScore += 100;
      else if (nm.startsWith(q)) rankScore += 32;
      else if (nm.includes(q)) rankScore += 14;

      matches.push({ idx: i, score: rankScore });
    }

    matches.sort((a, b) => b.score - a.score);
    return matches.slice(0, limit).map((m) => m.idx);
  }

  function renderDropdown(indices) {
    state.dropdownItems = indices;
    state.dropdownActive = indices.length > 0 ? 0 : -1;

    if (indices.length === 0) {
      els.searchDropdown.innerHTML = `<div style="padding:14px;color:var(--text-muted);font-size:0.86rem;">Nenhum jogo encontrado com esse nome.</div>`;
      els.searchDropdown.classList.remove("hidden");
      return;
    }

    const html = indices
      .map((idx, pos) => {
        const g = state.catalog.games[idx];
        const appid = g[C.APPID];
        const name = g[C.NAME];
        const devs = gameDevs(g).slice(0, 2).join(", ");
        const pct = rawPositivePct(g);
        const total = g[C.POS] + g[C.NEG];
        return `
          <div class="search-item ${pos === 0 ? "active" : ""}" data-idx="${idx}" role="option">
            <img src="${headerImgUrl(appid)}" alt="" loading="lazy" onerror="__steamImgErr(this, ${appid}, '${escapeHtml(name)}')" />
            <div style="min-width:0">
              <div class="search-item-title">${escapeHtml(name)}</div>
              <div class="search-item-meta">${g[C.YEAR]} • ${escapeHtml(devs)} • ${formatPrice(g[C.PRICE])}</div>
            </div>
            <span class="search-item-rating">${pct}% (${formatNumber(total)})</span>
          </div>
        `;
      })
      .join("");

    els.searchDropdown.innerHTML = html;
    els.searchDropdown.classList.remove("hidden");
  }

  function closeDropdown() {
    els.searchDropdown.classList.add("hidden");
    state.dropdownItems = [];
    state.dropdownActive = -1;
  }

  // -------------------------------------------------------------------------
  // Starter Showcase Grid
  // -------------------------------------------------------------------------
  function renderStarterGrid() {
    if (!state.catalog) return;
    const genreFilter = state.starterGenre;
    const items = state.featuredIndices.filter((idx) => {
      if (genreFilter === "all") return true;
      return gameGenres(state.catalog.games[idx]).includes(genreFilter);
    });

    els.starterGrid.innerHTML = items
      .map((idx) => {
        const g = state.catalog.games[idx];
        const appid = g[C.APPID];
        const name = g[C.NAME];
        const pct = rawPositivePct(g);
        const tags = gameTags(g).slice(0, 3);
        return `
          <article class="starter-card" data-select-idx="${idx}" tabindex="0" role="button" aria-label="Recomendar jogos parecidos com ${escapeHtml(name)}">
            <div class="starter-img-wrap">
              <img src="${headerImgUrl(appid)}" alt="${escapeHtml(name)}" loading="lazy" onerror="__steamImgErr(this, ${appid}, '${escapeHtml(name)}')" />
            </div>
            <div class="starter-body">
              <div class="starter-title" title="${escapeHtml(name)}">${escapeHtml(name)}</div>
              <div class="starter-meta">
                <span>${g[C.YEAR]} • ${formatPrice(g[C.PRICE])}</span>
                <span class="rating-chip ${ratingClass(pct)}">${pct}% ★</span>
              </div>
              <div class="starter-tags">
                ${tags.map((t) => `<span class="mini-tag">${escapeHtml(t)}</span>`).join("")}
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  // -------------------------------------------------------------------------
  // Seed Selection, Multi-Game Blend & Live ML Re-Ranking
  // -------------------------------------------------------------------------
  async function renderSelectedSeeds(scrollIntoView = true) {
    if (state.selectedIndices.length === 0) {
      showStarterHome();
      return;
    }

    const appids = state.selectedIndices.map((i) => state.catalog.games[i][C.APPID]);
    const hash = appids.length === 1 ? `#game=${appids[0]}` : `#blend=${appids.join(",")}`;
    window.history.replaceState(null, "", hash);

    els.starterSection.classList.add("hidden");
    els.resultsWorkspace.classList.remove("hidden");
    els.recsGrid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;">Carregando vetores de similaridade ML...</div>`;

    try {
      const shardEntries = await Promise.all(state.selectedIndices.map((i) => fetchGameShardData(i)));
      renderSeedPanel(shardEntries);
      computeAndRenderRecommendations(shardEntries);
      if (scrollIntoView) {
        els.resultsWorkspace.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (err) {
      console.error(err);
      els.recsGrid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;">Erro ao carregar shard de recomendações.</div>`;
    }
  }

  async function selectGame(idx, appendBlend = false) {
    if (!state.catalog) return;
    closeDropdown();

    if (appendBlend) {
      if (state.selectedIndices.includes(idx)) return;
      if (state.selectedIndices.length >= 3) {
        state.selectedIndices.shift();
      }
      state.selectedIndices.push(idx);
    } else {
      state.selectedIndices = [idx];
    }

    await renderSelectedSeeds(true);
  }

  function renderSeedPanel(shardEntries) {
    if (state.selectedIndices.length === 1) {
      const idx = state.selectedIndices[0];
      const g = state.catalog.games[idx];
      const shard = shardEntries[0];
      const appid = g[C.APPID];
      const name = g[C.NAME];
      const devs = gameDevs(g).join(", ") || "Desconhecida";
      const genres = gameGenres(g).join(" · ");
      const total = g[C.POS] + g[C.NEG];
      const pct = rawPositivePct(g);
      const weightedTags = (shard.t || []).slice(0, 7);

      els.seedPanel.innerHTML = `
        <div class="seed-single">
          <div>
            <div class="seed-banner-wrap">
              <img src="${headerImgUrl(appid)}" alt="${escapeHtml(name)}" onerror="__steamImgErr(this, ${appid}, '${escapeHtml(name)}')" />
            </div>
            <div style="display:flex;gap:8px;margin-top:10px;">
              <a class="btn btn-secondary btn-sm" style="flex:1" href="https://store.steampowered.com/app/${appid}/" target="_blank" rel="noopener noreferrer">
                Abrir na Steam ↗
              </a>
            </div>
          </div>
          <div>
            <div class="seed-kicker">
              <span class="seed-badge">Jogo Base Selecionado</span>
              <span class="mini-tag">${escapeHtml(genres)}</span>
              <span class="mini-tag">${platformLabel(g[C.PLATS])}</span>
            </div>
            <div class="seed-title-row">
              <h2 class="seed-title">${escapeHtml(name)}</h2>
              <span class="rec-price ${g[C.PRICE] === 0 ? "free" : ""}">${formatPrice(g[C.PRICE])}</span>
            </div>
            <div class="seed-meta-line">
              <span>Ano: <strong>${g[C.YEAR]}</strong></span>
              <span>Dev: <strong>${escapeHtml(devs)}</strong></span>
              <span>Avaliações: <strong class="rating-chip ${ratingClass(pct)}">${pct}% positivas</strong> (${formatNumber(total)})</span>
              <span>Estimativa donos: <strong>${escapeHtml(state.catalog.owners[g[C.OWNERS]] || "N/A")}</strong></span>
            </div>
            <p class="seed-desc">${escapeHtml(shard.d || "Sem descrição disponível.")}</p>
            <div class="seed-tags-row">
              ${weightedTags
                .map(([tid, weightPct]) => `
                  <span class="seed-tag-pill" title="Força relativa da tag no SteamSpy: ${weightPct}%">
                    ${escapeHtml(state.catalog.tags[tid])}
                    <span class="seed-tag-bar"><i style="width:${weightPct}%"></i></span>
                  </span>
                `)
                .join("")}
            </div>
          </div>
        </div>
      `;
    } else {
      // Multi-Game Blend Header (2 or 3 games)
      const cardsHtml = state.selectedIndices
        .map((idx) => {
          const g = state.catalog.games[idx];
          const appid = g[C.APPID];
          const name = g[C.NAME];
          return `
            <div class="blend-chip-card">
              <img src="${headerImgUrl(appid)}" alt="" onerror="__steamImgErr(this, ${appid}, '${escapeHtml(name)}')" />
              <div class="blend-chip-info">
                <div class="blend-chip-title">${escapeHtml(name)}</div>
                <div class="blend-chip-sub">${g[C.YEAR]} • ${escapeHtml(gameDevs(g)[0] || "")}</div>
              </div>
              <button class="blend-remove" data-remove-blend="${idx}" title="Remover da mistura" aria-label="Remover ${escapeHtml(name)}">×</button>
            </div>
          `;
        })
        .join("");

      els.seedPanel.innerHTML = `
        <div class="blend-header">
          <div>
            <span class="seed-badge">Modo Mistura Ativo (${state.selectedIndices.length}/3 jogos)</span>
            <h2 style="margin-top:6px;">Combinando o DNA dos seus jogos favoritos</h2>
          </div>
          <button class="btn btn-ghost btn-sm" id="btn-clear-blend" type="button">Voltar para 1 jogo</button>
        </div>
        <div class="blend-cards">${cardsHtml}</div>
      `;
    }
  }

  function getNormalizedWeights() {
    const w = state.weights;
    const sum = w.tags + w.story + w.type + w.dev + w.meta;
    if (sum <= 0) return { tags: 0.42, story: 0.26, type: 0.14, dev: 0.10, meta: 0.08 };
    return {
      tags: w.tags / sum,
      story: w.story / sum,
      type: w.type / sum,
      dev: w.dev / sum,
      meta: w.meta / sum,
    };
  }

  function computeAndRenderRecommendations(shardEntries) {
    const nw = getNormalizedWeights();
    const selectedSet = new Set(state.selectedIndices);
    const seedDevIds = new Set();
    const seedTagIds = new Set();

    for (const sIdx of state.selectedIndices) {
      const sg = state.catalog.games[sIdx];
      for (const d of sg[C.DEVS]) seedDevIds.add(d);
      for (const t of sg[C.TAGS]) seedTagIds.add(t);
    }

    // Aggregate candidates across 1..3 selected seed games
    // Each rec tuple in shard: [target_idx, s_tags, s_story, s_type, s_dev, s_meta] (0..1000)
    const candMap = new Map();
    const numSeeds = shardEntries.length;

    for (let s = 0; s < numSeeds; s++) {
      const recs = shardEntries[s].r || [];
      for (let i = 0; i < recs.length; i++) {
        const [tIdx, st, ss, sty, sd, sm] = recs[i];
        if (selectedSet.has(tIdx)) continue;
        if (!candMap.has(tIdx)) {
          candMap.set(tIdx, { tIdx, st: 0, ss: 0, sty: 0, sd: 0, sm: 0, hits: 0 });
        }
        const acc = candMap.get(tIdx);
        acc.st += st / 1000;
        acc.ss += ss / 1000;
        acc.sty += sty / 1000;
        acc.sd += sd / 1000;
        acc.sm += sm / 1000;
        acc.hits += 1;
      }
    }

    const scored = [];
    for (const acc of candMap.values()) {
      const g = state.catalog.games[acc.tIdx];

      // Apply user filters
      if (state.filters.price === "free" && g[C.PRICE] !== 0) continue;
      if (state.filters.price === "10" && g[C.PRICE] > 1000) continue;
      if (state.filters.price === "20" && g[C.PRICE] > 2000) continue;
      if (state.filters.platform && !(g[C.PLATS] & state.filters.platform)) continue;
      if (state.filters.minRating > 0 && rawPositivePct(g) < state.filters.minRating) continue;

      const sameDev = g[C.DEVS].some((d) => seedDevIds.has(d));
      if (state.filters.diffDev && sameDev) continue;

      // Average across seeds (with synergy bonus when matching multiple seeds in Blend Mode)
      const denom = numSeeds;
      const st = acc.st / denom;
      const ss = acc.ss / denom;
      const sty = acc.sty / denom;
      const sd = acc.sd / denom;
      const sm = acc.sm / denom;

      const cTags = nw.tags * st;
      const cStory = nw.story * ss;
      const cType = nw.type * sty;
      const cDev = nw.dev * sd;
      const cMeta = nw.meta * sm;

      let contentSim = cTags + cStory + cType + cDev + cMeta;
      if (numSeeds > 1 && acc.hits > 1) {
        contentSim *= 1 + 0.12 * (acc.hits - 1);
      }

      const qual = g[C.QUAL] / 1000;
      const pop = popScore(g);
      let finalScore = contentSim;

      if (state.mode === "balanced") {
        finalScore = contentSim * (0.76 + 0.16 * qual + 0.08 * pop);
      } else if (state.mode === "gems") {
        const isGem = qual >= 0.72 && (g[C.POS] + g[C.NEG]) < 5000 ? 1 : 0;
        const gemBoost = 1 + 0.28 * isGem * (1 - pop);
        finalScore = contentSim * (0.74 + 0.26 * qual) * gemBoost;
      }

      scored.push({
        tIdx: acc.tIdx,
        finalScore,
        contentSim,
        st, ss, sty, sd, sm,
        cTags, cStory, cType, cDev, cMeta,
        sameDev,
        isHiddenGem: qual >= 0.76 && (g[C.POS] + g[C.NEG]) >= 30 && (g[C.POS] + g[C.NEG]) < 3500,
        blendHits: acc.hits,
      });
    }

    scored.sort((a, b) => b.finalScore - a.finalScore);
    const top = scored.slice(0, 15);

    els.resultsCounter.textContent = `${top.length} exibidos (de ${scored.length} candidatos filtrados)`;

    if (top.length === 0) {
      els.recsGrid.innerHTML = "";
      els.recsEmpty.classList.remove("hidden");
      return;
    }

    els.recsEmpty.classList.add("hidden");

    // Normalize display score nicely to readable Match % (capped at 99%)
    els.recsGrid.innerHTML = top
      .map((item, rank) => {
        const g = state.catalog.games[item.tIdx];
        const appid = g[C.APPID];
        const name = g[C.NAME];
        const devs = gameDevs(g).slice(0, 2).join(", ") || "Indie";
        const pct = rawPositivePct(g);
        const total = g[C.POS] + g[C.NEG];
        // Smooth monotonic calibration from multi-modal cosine space into intuitive Match %
        const matchPct = Math.min(99, Math.max(15, Math.round(98 * Math.pow(Math.min(1, item.finalScore / 0.72), 0.68))));

        // Stacked contribution proportions for XAI bar
        const cSum = Math.max(0.0001, item.cTags + item.cStory + item.cType + item.cDev + item.cMeta);
        const wTags = (item.cTags / cSum) * 100;
        const wStory = (item.cStory / cSum) * 100;
        const wType = (item.cType / cSum) * 100;
        const wDev = (item.cDev / cSum) * 100;
        const wMeta = (item.cMeta / cSum) * 100;

        // Shared tags first, then distinctive tags
        const tagIds = g[C.TAGS];
        const sharedTagIds = tagIds.filter((tid) => seedTagIds.has(tid));
        const otherTagIds = tagIds.filter((tid) => !seedTagIds.has(tid));
        const orderedTags = [
          ...sharedTagIds.slice(0, 4).map((tid) => ({ label: state.catalog.tags[tid], shared: true })),
          ...otherTagIds.slice(0, Math.max(1, 5 - Math.min(4, sharedTagIds.length))).map((tid) => ({ label: state.catalog.tags[tid], shared: false })),
        ];

        const blendBadge =
          numSeeds > 1 && item.blendHits > 1
            ? `<span class="gem-pill">Combina ${item.blendHits}/${numSeeds} jogos</span>`
            : "";

        return `
          <article class="rec-card">
            <div class="rec-media">
              <img src="${headerImgUrl(appid)}" alt="${escapeHtml(name)}" loading="lazy" onerror="__steamImgErr(this, ${appid}, '${escapeHtml(name)}')" />
              <span class="rec-rank">#${rank + 1}</span>
              <span class="rec-score-badge" title="Afinidade calibrada do Ensemble ML (score bruto: ${(item.finalScore * 100).toFixed(1)}%)">${matchPct}% match</span>
            </div>

            <div class="rec-body">
              <div class="rec-head">
                <h3 class="rec-title">${escapeHtml(name)}</h3>
                <span class="rec-price ${g[C.PRICE] === 0 ? "free" : ""}">${formatPrice(g[C.PRICE])}</span>
              </div>

              <div class="rec-subline">
                <span>${g[C.YEAR]}</span>
                <span>•</span>
                <span>${escapeHtml(devs)}</span>
                <span>•</span>
                <span class="rating-chip ${ratingClass(pct)}" title="${g[C.POS].toLocaleString("pt-BR")} positivas / ${g[C.NEG].toLocaleString("pt-BR")} negativas">
                  ${pct}% (${formatNumber(total)})
                </span>
                ${item.sameDev ? `<span class="same-dev-pill">Mesmo Estúdio</span>` : ""}
                ${item.isHiddenGem ? `<span class="gem-pill">✦ Joia Escondida</span>` : ""}
                ${blendBadge}
              </div>

              <div class="xai-box" title="Similaridade individual em cada modalidade do ML">
                <div class="xai-stacked-bar">
                  <div class="xai-seg sig-tags" style="width:${wTags.toFixed(1)}%"></div>
                  <div class="xai-seg sig-story" style="width:${wStory.toFixed(1)}%"></div>
                  <div class="xai-seg sig-type" style="width:${wType.toFixed(1)}%"></div>
                  <div class="xai-seg sig-dev" style="width:${wDev.toFixed(1)}%"></div>
                  <div class="xai-seg sig-meta" style="width:${wMeta.toFixed(1)}%"></div>
                </div>
                <div class="xai-nums">
                  <span><i class="sig-dot sig-tags"></i>${Math.round(item.st * 100)}%</span>
                  <span><i class="sig-dot sig-story"></i>${Math.round(item.ss * 100)}%</span>
                  <span><i class="sig-dot sig-type"></i>${Math.round(item.sty * 100)}%</span>
                  <span><i class="sig-dot sig-dev"></i>${Math.round(item.sd * 100)}%</span>
                  <span><i class="sig-dot sig-meta"></i>${Math.round(item.sm * 100)}%</span>
                </div>
              </div>

              <div class="rec-tags">
                ${orderedTags
                  .map(
                    (t) =>
                      `<span class="mini-tag ${t.shared ? "shared" : ""}" title="${
                        t.shared ? "Tag em comum com o jogo base" : "Tag deste jogo"
                      }">${t.shared ? "✓ " : ""}${escapeHtml(t.label)}</span>`
                  )
                  .join("")}
              </div>

              <div class="rec-actions">
                <button class="btn btn-primary btn-sm btn-pivot" data-pivot-idx="${item.tIdx}" type="button">
                  Usar como base
                </button>
                <button class="btn btn-ghost btn-sm" data-blend-idx="${item.tIdx}" type="button" title="Adicionar este jogo à mistura">
                  + Misturar
                </button>
                <a class="btn btn-ghost btn-sm" href="https://store.steampowered.com/app/${appid}/" target="_blank" rel="noopener noreferrer" title="Abrir página na Steam">
                  Steam ↗
                </a>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function refreshCurrentRecommendations() {
    if (state.selectedIndices.length === 0) return;
    const shardEntries = await Promise.all(state.selectedIndices.map((i) => fetchGameShardData(i)));
    computeAndRenderRecommendations(shardEntries);
  }

  // -------------------------------------------------------------------------
  // Analytics & Model Benchmark View
  // -------------------------------------------------------------------------
  async function renderAnalyticsView() {
    if (state.analyticsRendered) return;
    try {
      const stats = await loadAnalyticsData();
      const ds = stats.dataset;
      const md = stats.model;
      const ev = md.evaluation;

      // KPIs
      const kpis = [
        { label: "Jogos no Modelo", value: ds.total_games.toLocaleString("pt-BR"), sub: `${ds.software_removed} softwares/utilitários removidos` },
        { label: "Tags Ponderadas", value: ds.unique_tags, sub: `Média de ${ds.avg_tags_per_game} tags/jogo (SteamSpy)` },
        { label: "Vocabulário NLP", value: md.feature_stats.story_vocab_size.toLocaleString("pt-BR"), sub: "Unigramas + Bigramas + 192D LSA" },
        { label: "Estúdios Únicos", value: ds.unique_developers.toLocaleString("pt-BR"), sub: "Limpos de estúdios de port Mac/Linux" },
        { label: "Jogos Grátis", value: ds.free_games.toLocaleString("pt-BR"), sub: `Mediana pagos: £${ds.median_price_paid.toFixed(2)}` },
        { label: "Arquitetura Estática", value: `${md.num_shards} shards`, sub: `${md.candidates_per_game} candidatos/jogo • Zero backend` },
      ];
      $("#kpi-grid").innerHTML = kpis
        .map(
          (k) => `
          <div class="kpi-card">
            <div class="kpi-label">${k.label}</div>
            <div class="kpi-value">${k.value}</div>
            <div class="kpi-sub">${k.sub}</div>
          </div>
        `
        )
        .join("");

      // Ablation Table
      $("#ablation-subtitle").textContent =
        `Avaliação em ${ev.n_franchise_queries} jogos de ${ev.n_franchises} franquias (100% title-blind: o nome do jogo NÃO entra nas features) + amostra estratificada de ${ev.n_stratified_queries} jogos.`;

      const rows = ev.ablations;
      const metricCols = [
        "franchise_hit5",
        "franchise_hit10",
        "franchise_mrr10",
        "genre_consistency",
        "tag_fidelity",
        "avg_rec_quality",
        "catalog_coverage",
      ];
      const maxPerCol = {};
      for (const col of metricCols) {
        maxPerCol[col] = Math.max(...rows.map((r) => r[col]));
      }

      $("#ablation-tbody").innerHTML = rows
        .map((r) => {
          const isMain = r.model.includes("Qualidade");
          const cells = metricCols
            .map((col) => {
              const val = r[col];
              const isBest = val >= maxPerCol[col] - 0.0005;
              return `<td class="num ${isBest ? "best-cell" : ""}">${(val * 100).toFixed(1)}%</td>`;
            })
            .join("");
          return `<tr class="${isMain ? "highlight-row" : ""}"><td>${escapeHtml(r.model)}</td>${cells}</tr>`;
        })
        .join("");

      // Releases by year chart
      const maxYear = Math.max(...ds.games_by_year.map(([, c]) => c));
      $("#chart-years").innerHTML = ds.games_by_year
        .map(([yr, cnt]) => {
          const hPct = Math.max(2, (cnt / maxYear) * 100);
          return `
            <div class="vbar-col" title="${yr}: ${cnt.toLocaleString("pt-BR")} jogos">
              <span class="vbar-val">${cnt >= 1000 ? (cnt / 1000).toFixed(1) + "k" : cnt}</span>
              <div class="vbar-fill" style="height:${hPct.toFixed(1)}%"></div>
              <span class="vbar-lbl">${String(yr).slice(2)}</span>
            </div>
          `;
        })
        .join("");

      // Top genres horizontal bar chart
      const topGenres = ds.top_genres.slice(0, 10);
      const maxG = topGenres[0][1];
      $("#chart-genres").innerHTML = topGenres
        .map(
          ([g, cnt]) => `
          <div class="hbar-row">
            <span class="hbar-name">${escapeHtml(g)}</span>
            <div class="hbar-track"><div class="hbar-fill" style="width:${((cnt / maxG) * 100).toFixed(1)}%"></div></div>
            <span class="hbar-count">${cnt.toLocaleString("pt-BR")}</span>
          </div>
        `
        )
        .join("");

      // Top tags horizontal bar chart
      const topTags = ds.top_tags.slice(0, 12);
      const maxT = topTags[0][1];
      $("#chart-tags").innerHTML = topTags
        .map(
          ([t, cnt]) => `
          <div class="hbar-row">
            <span class="hbar-name">${escapeHtml(t)}</span>
            <div class="hbar-track"><div class="hbar-fill alt" style="width:${((cnt / maxT) * 100).toFixed(1)}%"></div></div>
            <span class="hbar-count">${cnt.toLocaleString("pt-BR")}</span>
          </div>
        `
        )
        .join("");

      // Price & Quality distributions
      const renderMiniBars = (obj) => {
        const entries = Object.entries(obj);
        const mx = Math.max(...entries.map(([, v]) => v));
        return entries
          .map(
            ([k, v]) => `
            <div class="hbar-row" style="grid-template-columns:125px 1fr 54px;margin-bottom:7px;">
              <span class="hbar-name" style="font-size:0.75rem">${escapeHtml(k)}</span>
              <div class="hbar-track"><div class="hbar-fill" style="width:${((v / mx) * 100).toFixed(1)}%"></div></div>
              <span class="hbar-count">${v.toLocaleString("pt-BR")}</span>
            </div>
          `
          )
          .join("");
      };

      $("#chart-distributions").innerHTML = `
        <div class="dist-col">
          <h3>Faixas de Preço</h3>
          ${renderMiniBars(ds.price_buckets)}
        </div>
        <div class="dist-col">
          <h3>Avaliação SteamDB</h3>
          ${renderMiniBars(ds.rating_buckets)}
        </div>
      `;

      state.analyticsRendered = true;
    } catch (err) {
      console.error("Erro ao renderizar analytics:", err);
    }
  }

  // -------------------------------------------------------------------------
  // Navigation, Hash Routing & Event Listeners
  // -------------------------------------------------------------------------
  function switchView(viewName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    els.viewRecommender.classList.toggle("hidden", viewName !== "recommender");
    els.viewAnalytics.classList.toggle("hidden", viewName !== "analytics");
    if (viewName === "analytics") {
      renderAnalyticsView();
    }
  }

  function showStarterHome() {
    state.selectedIndices = [];
    els.resultsWorkspace.classList.add("hidden");
    els.starterSection.classList.remove("hidden");
    els.searchInput.value = "";
    els.searchClear.classList.add("hidden");
    els.searchKbd.classList.remove("hidden");
    window.history.replaceState(null, "", "#");
  }

  function handleInitialHash() {
    const h = window.location.hash || "";
    if (h.startsWith("#game=")) {
      const aid = Number(h.slice(6));
      if (state.appidToIdx.has(aid)) {
        state.selectedIndices = [state.appidToIdx.get(aid)];
        renderSelectedSeeds(false);
      }
    } else if (h.startsWith("#blend=")) {
      const aids = h.slice(7).split(",").map(Number).filter((a) => state.appidToIdx.has(a));
      if (aids.length > 0) {
        state.selectedIndices = aids.slice(0, 3).map((a) => state.appidToIdx.get(a));
        renderSelectedSeeds(false);
      }
    }
  }

  function syncSlidersUI() {
    const nw = getNormalizedWeights();
    for (const key of ["tags", "story", "type", "dev", "meta"]) {
      const inp = document.querySelector(`input[data-weight="${key}"]`);
      if (inp) inp.value = String(state.weights[key]);
      const lbl = $(`#val-${key}`);
      if (lbl) lbl.textContent = `${Math.round(nw[key] * 100)}%`;
    }
  }

  function bindEvents() {
    // View tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    els.brandHome.addEventListener("click", (e) => {
      e.preventDefault();
      switchView("recommender");
      showStarterHome();
    });

    // Search input + keyboard nav
    let searchTimer = null;
    els.searchInput.addEventListener("input", () => {
      const val = els.searchInput.value;
      els.searchClear.classList.toggle("hidden", !val);
      els.searchKbd.classList.toggle("hidden", Boolean(val));
      clearTimeout(searchTimer);
      if (!val.trim()) {
        closeDropdown();
        return;
      }
      searchTimer = setTimeout(() => {
        renderDropdown(searchCatalog(val, 10));
      }, 65);
    });

    els.searchInput.addEventListener("keydown", (e) => {
      if (els.searchDropdown.classList.contains("hidden")) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        state.dropdownActive = (state.dropdownActive + 1) % Math.max(1, state.dropdownItems.length);
        updateDropdownHighlight();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        state.dropdownActive =
          (state.dropdownActive - 1 + state.dropdownItems.length) % Math.max(1, state.dropdownItems.length);
        updateDropdownHighlight();
      } else if (e.key === "Enter" && state.dropdownActive >= 0) {
        e.preventDefault();
        const chosen = state.dropdownItems[state.dropdownActive];
        els.searchInput.value = state.catalog.games[chosen][C.NAME];
        selectGame(chosen, false);
      } else if (e.key === "Escape") {
        closeDropdown();
      }
    });

    function updateDropdownHighlight() {
      els.searchDropdown.querySelectorAll(".search-item").forEach((el, i) => {
        el.classList.toggle("active", i === state.dropdownActive);
        if (i === state.dropdownActive) el.scrollIntoView({ block: "nearest" });
      });
    }

    els.searchDropdown.addEventListener("click", (e) => {
      const item = e.target.closest(".search-item");
      if (!item) return;
      const idx = Number(item.dataset.idx);
      els.searchInput.value = state.catalog.games[idx][C.NAME];
      selectGame(idx, false);
    });

    els.searchClear.addEventListener("click", () => {
      els.searchInput.value = "";
      els.searchClear.classList.add("hidden");
      els.searchKbd.classList.remove("hidden");
      closeDropdown();
      els.searchInput.focus();
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".search-box-wrap")) closeDropdown();
    });

    // Global "/" shortcut to focus search
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && document.activeElement !== els.searchInput && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        switchView("recommender");
        els.searchInput.focus();
        els.searchInput.select();
      }
    });

    // Random highly rated game button
    els.btnRandom.addEventListener("click", () => {
      if (!state.catalog) return;
      const games = state.catalog.games;
      const goodPool = [];
      for (let i = 0; i < games.length; i++) {
        if (games[i][C.QUAL] >= 780 && games[i][C.POS] + games[i][C.NEG] >= 400) {
          goodPool.push(i);
        }
      }
      const pick = goodPool[Math.floor(Math.random() * goodPool.length)];
      els.searchInput.value = games[pick][C.NAME];
      els.searchClear.classList.remove("hidden");
      els.searchKbd.classList.add("hidden");
      selectGame(pick, false);
    });

    // Starter genre pills
    els.starterPills.addEventListener("click", (e) => {
      const pill = e.target.closest(".pill");
      if (!pill) return;
      state.starterGenre = pill.dataset.starterFilter;
      els.starterPills.querySelectorAll(".pill").forEach((p) => p.classList.toggle("active", p === pill));
      renderStarterGrid();
    });

    // Starter card clicks
    els.starterGrid.addEventListener("click", (e) => {
      const card = e.target.closest("[data-select-idx]");
      if (!card) return;
      const idx = Number(card.dataset.selectIdx);
      els.searchInput.value = state.catalog.games[idx][C.NAME];
      els.searchClear.classList.remove("hidden");
      els.searchKbd.classList.add("hidden");
      selectGame(idx, false);
    });

    els.starterGrid.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      const card = e.target.closest("[data-select-idx]");
      if (!card) return;
      e.preventDefault();
      selectGame(Number(card.dataset.selectIdx), false);
    });

    // Recommendation card actions (Pivot / Blend)
    els.recsGrid.addEventListener("click", (e) => {
      const pivot = e.target.closest("[data-pivot-idx]");
      if (pivot) {
        const idx = Number(pivot.dataset.pivotIdx);
        els.searchInput.value = state.catalog.games[idx][C.NAME];
        selectGame(idx, false);
        return;
      }
      const blend = e.target.closest("[data-blend-idx]");
      if (blend) {
        const idx = Number(blend.dataset.blendIdx);
        selectGame(idx, true);
      }
    });

    // Seed panel blend removal
    els.seedPanel.addEventListener("click", (e) => {
      const rem = e.target.closest("[data-remove-blend]");
      if (rem) {
        const idxToRem = Number(rem.dataset.removeBlend);
        state.selectedIndices = state.selectedIndices.filter((i) => i !== idxToRem);
        renderSelectedSeeds(false);
        return;
      }
      if (e.target.id === "btn-clear-blend" && state.selectedIndices.length > 0) {
        selectGame(state.selectedIndices[0], false);
      }
    });

    // Mode switcher
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mode = btn.dataset.mode;
        document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
        refreshCurrentRecommendations();
      });
    });

    // Toggle weights drawer
    els.toggleWeightsBtn.addEventListener("click", () => {
      const open = els.weightsDrawer.classList.toggle("hidden");
      els.toggleWeightsBtn.setAttribute("aria-expanded", String(!open));
    });

    els.btnBackFeatured.addEventListener("click", showStarterHome);

    // Preset chips
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = WEIGHT_PRESETS[btn.dataset.preset];
        if (!p) return;
        state.weights = { ...p };
        syncSlidersUI();
        refreshCurrentRecommendations();
      });
    });

    // Live sliders
    document.querySelectorAll("input[data-weight]").forEach((inp) => {
      inp.addEventListener("input", () => {
        state.weights[inp.dataset.weight] = Number(inp.value);
        syncSlidersUI();
        refreshCurrentRecommendations();
      });
    });

    // Filters
    els.filterPrice.addEventListener("change", () => {
      state.filters.price = els.filterPrice.value;
      refreshCurrentRecommendations();
    });
    els.filterPlatform.addEventListener("change", () => {
      state.filters.platform = Number(els.filterPlatform.value);
      refreshCurrentRecommendations();
    });
    els.filterRating.addEventListener("change", () => {
      state.filters.minRating = Number(els.filterRating.value);
      refreshCurrentRecommendations();
    });
    els.filterDiffDev.addEventListener("change", () => {
      state.filters.diffDev = els.filterDiffDev.checked;
      refreshCurrentRecommendations();
    });
    els.btnResetFilters.addEventListener("click", () => {
      state.filters = { price: "any", platform: 0, minRating: 0, diffDev: false };
      els.filterPrice.value = "any";
      els.filterPlatform.value = "0";
      els.filterRating.value = "0";
      els.filterDiffDev.checked = false;
      refreshCurrentRecommendations();
    });
  }

  // Boot
  bindEvents();
  syncSlidersUI();
  loadInitialData();
})();
