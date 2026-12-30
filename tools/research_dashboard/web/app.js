/* Research Observability & Experiment Dashboard frontend (zero external deps, strict CSP safe). */
(function () {
  "use strict";

  const STORAGE_KEY = "wsp_dashboard_visit_v1";

  const EVIDENCE_BADGE_CLASS = {
    Supported: "badge-emerald",
    "Directionally Supported": "badge-cyan",
    "In Progress": "badge-cyan",
    Inconclusive: "badge-amber",
    Contradicted: "badge-crimson",
    Untested: "badge-slate",
    Parked: "badge-slate",
  };

  const STATUS_BADGE_CLASS = {
    completed: "badge-emerald",
    running: "badge-cyan",
    queued: "badge-amber",
    proposed: "badge-purple",
    inconclusive: "badge-amber",
    falsified: "badge-crimson",
    blocked: "badge-crimson",
    parked: "badge-slate",
  };

  const CLASSIFICATION_LABELS = {
    replication: "Replication",
    engineering_validation: "Engineering Validation",
    extension: "Extension",
    potentially_novel: "Potentially Novel",
    redundant: "Redundant",
  };

  const RECOMMENDATION_LABELS = {
    continue: "Continue",
    consolidate: "Consolidate",
    defer: "Defer",
    retire: "Retire",
  };

  const RECOMMENDATION_BADGE_CLASS = {
    continue: "badge-emerald",
    consolidate: "badge-cyan",
    defer: "badge-amber",
    retire: "badge-slate",
  };

  function isSafeHttpUrl(url) {
    if (typeof url !== "string") return false;
    const trimmed = url.trim();
    return /^https?:\/\//i.test(trimmed);
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearEl(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function parseTs(iso) {
    if (!iso) return null;
    const ms = Date.parse(iso);
    return Number.isFinite(ms) ? ms : null;
  }

  function fmtDuration(seconds) {
    if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) {
      return "n/a";
    }
    const s = Math.max(0, Math.round(Number(seconds)));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return h + "h " + m + "m";
    if (m > 0) return m + "m " + rem + "s";
    return rem + "s";
  }

  function fmtNumber(val) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "0";
    return Number(val).toLocaleString("en-US");
  }

  function fmtRelative(iso, refMs) {
    const ms = parseTs(iso);
    if (ms === null) return "unknown";
    const diffS = Math.round((refMs - ms) / 1000);
    if (diffS < 60 && diffS >= 0) return diffS + "s ago";
    if (diffS < 3600 && diffS >= 0) return Math.round(diffS / 60) + "m ago";
    if (diffS < 86400 && diffS >= 0) return Math.round(diffS / 3600) + "h ago";
    return iso.replace("T", " ").replace("Z", " UTC");
  }

  function loadVisitState() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_err) {
      return null;
    }
  }

  function saveVisitState(snapshot) {
    const state = {
      last_visit_at: snapshot.generated_at || new Date().toISOString(),
      last_seen_snapshot_sha: snapshot.snapshot_sha256 || null,
      last_seen_node_ids: (snapshot.nodes || []).map(function (n) { return n.id; }),
      last_seen_run_ids: (snapshot.runs || []).map(function (r) { return r.run_id; }),
    };
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_err) {
      // Ignore storage quota errors in restricted environments.
    }
    return state;
  }

  async function fetchSnapshot() {
    const candidates = ["./api/snapshot.json", "./snapshot.json"];
    let lastError = "Unable to load snapshot.json";
    for (let i = 0; i < candidates.length; i += 1) {
      const url = candidates[i];
      try {
        const res = await window.fetch(url, { cache: "no-store" });
        if (res.ok) {
          return await res.json();
        }
        lastError = url + " returned HTTP " + res.status;
      } catch (err) {
        lastError = url + ": " + String(err);
      }
    }
    throw new Error(lastError);
  }

  function computeWindowCutoff(windowKey, snapshot, visitState) {
    const refMs = parseTs(snapshot.generated_at) || Date.now();
    if (windowKey === "all") return null;
    if (windowKey === "24h") return refMs - 24 * 3600 * 1000;
    if (windowKey === "7d") return refMs - 7 * 24 * 3600 * 1000;
    if (windowKey === "since_last_visit") {
      if (visitState && visitState.last_visit_at) {
        return parseTs(visitState.last_visit_at);
      }
      return null;
    }
    return null;
  }

  function getChangedNodeIds(snapshot, visitState, cutoffMs) {
    const changed = new Set();
    const seenNodes = new Set((visitState && visitState.last_seen_node_ids) || []);
    (snapshot.nodes || []).forEach(function (n) {
      if (visitState && !seenNodes.has(n.id)) {
        changed.add(n.id);
        return;
      }
      if (cutoffMs !== null) {
        const ts = parseTs(n.updated_at);
        if (ts !== null && ts > cutoffMs) {
          changed.add(n.id);
        }
      } else if (n.status === "running" || n.kind === "finding") {
        changed.add(n.id);
      }
    });
    return changed;
  }

  function renderHeaderFreshness(snapshot) {
    const refMs = Date.now();
    const schemaBadge = document.getElementById("schema-badge");
    const snapEl = document.getElementById("snapshot-freshness");
    const telEl = document.getElementById("telemetry-freshness");
    const compBadge = document.getElementById("compute-freshness-badge");

    schemaBadge.textContent =
      (snapshot.schema || "wsp-research-snapshot/v1") +
      (snapshot.snapshot_sha256 ? " \u00b7 " + snapshot.snapshot_sha256.slice(0, 8) : "");

    snapEl.textContent = "Snapshot: " + (snapshot.generated_at || "unknown");
    snapEl.className = "freshness-pill fresh-ok";

    const tel = snapshot.telemetry || {};
    if (tel.available && tel.collected_at) {
      const label = "Telemetry: " + tel.collected_at + " (" + fmtRelative(tel.collected_at, refMs) + ")";
      telEl.textContent = label;
      telEl.className = "freshness-pill fresh-ok";
      compBadge.textContent = label;
      compBadge.className = "freshness-pill fresh-ok";
    } else {
      telEl.textContent = "Telemetry: unavailable";
      telEl.className = "freshness-pill fresh-warn";
      compBadge.textContent = "Telemetry unavailable";
      compBadge.className = "freshness-pill fresh-warn";
    }
  }

  const EXCEPTION_TYPE_LABELS = {
    human_decision_required: "Needs Your Decision",
    blocked_or_stalled: "Blocked / Stalled",
    broken_evaluator_or_unusable: "Evaluator / Unusable Result",
    budget_overrun: "Budget Overrun",
    contradicted_finding: "Contradicted Finding",
    idle_capacity_with_queued_work: "Idle Capacity",
    undocumented_repeat: "Undocumented Repeat",
  };

  function appendOptionList(parent, options) {
    if (!Array.isArray(options) || options.length === 0) return;
    const wrap = el("div", "decision-options");
    wrap.appendChild(el("span", "decision-options-label", "Options:"));
    const ul = el("ul", "decision-options-list");
    options.forEach(function (opt) {
      if (opt && String(opt).trim()) {
        ul.appendChild(el("li", null, String(opt).trim()));
      }
    });
    wrap.appendChild(ul);
    parent.appendChild(wrap);
  }

  function renderExceptions(snapshot) {
    const container = document.getElementById("exception-strip");
    clearEl(container);
    const exceptions = snapshot.exceptions || [];

    if (exceptions.length === 0) {
      container.appendChild(
        el("div", "exception-quiet-pill", "No exceptions requiring intervention")
      );
      return;
    }

    const hasCritical = exceptions.some(function (e) { return e.severity === "critical"; });
    const banner = el("div", "exception-banner" + (hasCritical ? " has-critical" : ""));

    const head = el("div", "exception-banner-head");
    head.appendChild(
      el(
        "h2",
        null,
        "Management by Exception \u2014 " + exceptions.length + " item(s) requiring attention"
      )
    );
    banner.appendChild(head);

    const list = el("div", "exception-list");
    exceptions.forEach(function (exc) {
      const sev = exc.severity || "warning";
      const excType = exc.type || exc.category || "exception";
      const card = el("article", "exception-card sev-" + sev);
      card.setAttribute("data-exception-type", excType);

      const top = el("div", "exception-card-top");
      const sevBadgeClass =
        sev === "critical" ? "badge-crimson" : sev === "warning" ? "badge-amber" : "badge-cyan";
      top.appendChild(el("span", "badge " + sevBadgeClass, sev.toUpperCase()));
      top.appendChild(el("span", "badge badge-slate", EXCEPTION_TYPE_LABELS[excType] || excType));
      if (exc.question_id) {
        top.appendChild(el("span", "badge badge-cyan", exc.question_id));
      }
      card.appendChild(top);
      card.appendChild(el("div", "exception-title", exc.title));
      card.appendChild(el("p", "exception-reason", exc.reason));
      appendOptionList(card, exc.options);
      card.appendChild(
        el(
          "p",
          "exception-action",
          (excType === "human_decision_required" ? "Recommended: " : "Action: ") +
            (exc.recommended_action || "Review details.")
        )
      );
      list.appendChild(card);
    });
    banner.appendChild(list);
    container.appendChild(banner);
  }

  function renderChanges(snapshot, visitState, windowKey) {
    const cutoffMs = computeWindowCutoff(windowKey, snapshot, visitState);
    const subtitle = document.getElementById("changes-subtitle");
    const kpis = document.getElementById("changes-kpis");
    const callout = document.getElementById("zero-material-callout");
    const grid = document.getElementById("changes-grid");
    clearEl(kpis);
    clearEl(grid);

    const allEvents = snapshot.change_events || [];
    const seenRunIds = new Set((visitState && visitState.last_seen_run_ids) || []);

    const inWindow = allEvents.filter(function (ev) {
      if (cutoffMs === null) return true;
      const ms = parseTs(ev.timestamp);
      if (ms !== null && ms > cutoffMs) return true;
      if (windowKey === "since_last_visit" && ev.run_id && !seenRunIds.has(ev.run_id)) {
        return true;
      }
      return false;
    });

    const completedRunsInWindow = inWindow.filter(function (e) {
      return e.category === "run_completed";
    });
    const materialEventsInWindow = inWindow.filter(function (e) {
      return Boolean(e.material_change);
    });

    if (windowKey === "since_last_visit") {
      if (visitState && visitState.last_visit_at) {
        subtitle.textContent =
          "Comparing current snapshot against your last caught-up visit (" +
          visitState.last_visit_at + ").";
      } else {
        subtitle.textContent =
          "First visit in this browser \u2014 showing full research history. Click 'Mark caught up' to set your baseline.";
      }
    } else if (windowKey === "24h") {
      subtitle.textContent = "Showing changes recorded in the last 24 hours.";
    } else if (windowKey === "7d") {
      subtitle.textContent = "Showing changes recorded in the last 7 days.";
    } else {
      subtitle.textContent = "Showing all recorded history in this snapshot.";
    }

    const cs = snapshot.compute_summary || {};
    const kpiItems = [
      ["Material changes", String(materialEventsInWindow.length)],
      ["Runs completed (window)", String(completedRunsInWindow.length)],
      ["Total wall-hours", String(cs.wall_hours || 0) + "h"],
      ["Total tokens", fmtNumber(cs.total_tokens || 0)],
    ];
    kpiItems.forEach(function (pair) {
      const chip = el("div", "kpi-chip");
      chip.appendChild(document.createTextNode(pair[0] + ": "));
      chip.appendChild(el("strong", null, pair[1]));
      kpis.appendChild(chip);
    });

    // Explicit honesty check: >= 1 completed run AND 0 material_change events in window.
    if (completedRunsInWindow.length >= 1 && materialEventsInWindow.length === 0) {
      callout.textContent =
        completedRunsInWindow.length +
        " experiment(s) completed since your last visit without materially changing our understanding.";
      callout.classList.remove("hidden");
    } else {
      callout.textContent = "";
      callout.classList.add("hidden");
    }

    // Always keep unresolved open human decisions visible even after "Mark caught up".
    const openDecisionItems = (snapshot.human_decisions || [])
      .filter(function (d) { return d && d.status === "open"; })
      .map(function (d) {
        const ms = parseTs(d.created_at);
        const isNew = cutoffMs === null || (ms !== null && ms > cutoffMs);
        return {
          summary: d.title || "Open decision",
          question_id: d.question_id,
          significance: d.summary || "",
          options: Array.isArray(d.options) ? d.options : [],
          recommended_action: d.recommended_action || "",
          stateLabel: isNew ? "New" : "Still open",
          isHumanDecision: true,
        };
      });
    const fallbackDecisionEvents = inWindow
      .filter(function (e) { return e.category === "human_decision"; })
      .map(function (e) {
        return {
          summary: e.summary,
          question_id: e.question_id,
          significance: e.significance,
          options: Array.isArray(e.options) ? e.options : [],
          recommended_action: e.recommended_action || "",
          stateLabel: "New",
          isHumanDecision: true,
        };
      });

    const buckets = [
      {
        title: "New Findings & Significance",
        items: inWindow.filter(function (e) { return e.category === "finding"; }),
        empty: "No new findings in this window.",
      },
      {
        title: "Hypotheses Strengthened / Weakened / Falsified",
        items: inWindow.filter(function (e) { return e.category === "hypothesis_shift"; }),
        empty: "No hypothesis state shifts in this window.",
      },
      {
        title: "Uncertainties Resolved or Discovered",
        items: inWindow.filter(function (e) { return e.category === "uncertainty"; }),
        empty: "No standalone uncertainty log changes in this window.",
      },
      {
        title: "Branches Opened, Advanced, or Closed",
        items: inWindow.filter(function (e) { return e.category === "branch"; }),
        empty: "No branch transitions in this window.",
      },
      {
        title: "Autonomous Decisions & Rationale",
        items: inWindow.filter(function (e) { return e.category === "autonomous_decision"; }),
        empty: "No autonomous aborts or escalations in this window.",
      },
      {
        title: "Decisions Requiring Your Attention",
        items: openDecisionItems.length > 0 ? openDecisionItems : fallbackDecisionEvents,
        empty: "No open human decisions.",
        noCap: true,
      },
    ];

    buckets.forEach(function (bucket) {
      const card = el("div", "change-bucket");
      const h3 = el("h3");
      h3.appendChild(document.createTextNode(bucket.title));
      h3.appendChild(el("span", "badge badge-slate", String(bucket.items.length)));
      card.appendChild(h3);

      if (bucket.items.length === 0) {
        card.appendChild(el("p", "empty-note", bucket.empty));
      } else {
        const ul = el("ul", "change-list");
        const visible = bucket.noCap ? bucket.items : bucket.items.slice(0, 6);
        visible.forEach(function (ev) {
          const li = el("li");
          const titleRow = el("div", "change-title-row");
          titleRow.appendChild(el("strong", null, ev.summary));
          if (ev.isHumanDecision && ev.stateLabel) {
            titleRow.appendChild(
              el("span", "badge " + (ev.stateLabel === "Still open" ? "badge-amber" : "badge-cyan"), ev.stateLabel)
            );
          }
          li.appendChild(titleRow);
          const detail = [ev.question_id, ev.significance].filter(Boolean).join(" \u2014 ");
          if (detail) {
            li.appendChild(el("span", "change-meta", detail));
          }
          if (ev.isHumanDecision) {
            appendOptionList(li, ev.options);
            if (ev.recommended_action) {
              li.appendChild(el("span", "change-meta", "Recommended: " + ev.recommended_action));
            }
          }
          ul.appendChild(li);
        });
        card.appendChild(ul);
      }
      grid.appendChild(card);
    });

    // Dedicated Compute Consumed vs Knowledge Gained card.
    const ratioCard = el("div", "change-bucket");
    const rh3 = el("h3");
    rh3.appendChild(document.createTextNode("Compute Consumed vs Knowledge Gained"));
    rh3.appendChild(el("span", "badge badge-cyan", "Efficiency"));
    ratioCard.appendChild(rh3);
    const ratioList = el("ul", "change-list");
    const r1 = el("li", null, "Recorded compute: " + (cs.wall_hours || 0) + " wall-hours and " + fmtNumber(cs.total_tokens || 0) + " tokens across " + (cs.completed_runs || 0) + " run(s).");
    const r2 = el("li", null, "Material knowledge changes (window): " + materialEventsInWindow.length + " vs " + completedRunsInWindow.length + " completed run(s).");
    const r3 = el("li", null, "Live runs: " + (cs.live_completed_runs || 0) + " completed, " + (cs.active_experiments_count || 0) + " active; Historical runs: " + (cs.historical_completed_runs || 0) + ".");
    ratioList.appendChild(r1);
    ratioList.appendChild(r2);
    ratioList.appendChild(r3);
    ratioCard.appendChild(ratioList);
    grid.appendChild(ratioCard);
  }

  function renderActiveExperiments(snapshot) {
    const container = document.getElementById("active-experiments-container");
    const countPill = document.getElementById("active-count-pill");
    clearEl(container);
    const active = snapshot.active_experiments || [];
    countPill.textContent = active.length + " active";

    if (active.length === 0) {
      container.appendChild(
        el("p", "empty-note", "Zero active experiments running right now.")
      );
      return;
    }

    active.forEach(function (exp) {
      const card = el("article", "exp-card");
      const head = el("div", "exp-card-head");
      head.appendChild(el("h3", null, exp.title || exp.proposal_id));

      const badges = el("div", "question-status-stack");
      badges.appendChild(
        el("span", "badge " + (STATUS_BADGE_CLASS[exp.status] || "badge-cyan"), exp.status)
      );
      if (exp.question_id) badges.appendChild(el("span", "badge badge-slate", exp.question_id));
      if (exp.variant_class) badges.appendChild(el("span", "badge badge-purple", exp.variant_class));
      head.appendChild(badges);
      card.appendChild(head);

      if (exp.progress_pct !== null && exp.progress_pct !== undefined) {
        const progWrap = el("div");
        const mline = el("div", "metric-line");
        mline.appendChild(el("span", null, "Progress"));
        mline.appendChild(el("strong", null, exp.progress_pct + "%"));
        progWrap.appendChild(mline);
        const prog = document.createElement("progress");
        prog.className = "meter";
        prog.max = 100;
        prog.value = Math.max(0, Math.min(100, Number(exp.progress_pct)));
        progWrap.appendChild(prog);
        card.appendChild(progWrap);
      }

      const metaRow = el("div", "exp-meta-row");
      metaRow.appendChild(el("span", null, "Elapsed: " + fmtDuration(exp.elapsed_s)));
      metaRow.appendChild(el("span", null, "ETA: " + fmtDuration(exp.eta_s)));
      metaRow.appendChild(el("span", null, "Resources: " + (exp.assigned_resources || "n/a")));
      card.appendChild(metaRow);

      const fields = el("div", "field-grid");
      [
        ["Why running:", exp.why_running],
        ["What's different:", exp.what_changed_plain],
        ["Expected learning:", exp.expected_learning],
        ["Next decision criterion:", exp.next_decision_criterion],
      ].forEach(function (pair) {
        if (!pair[1]) return;
        const row = el("div", "field-row");
        row.appendChild(el("strong", null, pair[0]));
        row.appendChild(document.createTextNode(String(pair[1])));
        fields.appendChild(row);
      });
      card.appendChild(fields);

      const det = document.createElement("details");
      det.className = "disclosure";
      det.appendChild(el("summary", null, "Dials, provenance hashes & artifacts"));
      const metaText = {
        proposal_id: exp.proposal_id,
        git_sha: exp.git_sha,
        run_hash: exp.run_hash,
        dials: exp.dials || {},
        artifact_links: exp.artifact_links || [],
      };
      if (exp.session) metaText.session = exp.session;
      det.appendChild(el("pre", "pre-json", JSON.stringify(metaText, null, 2)));
      card.appendChild(det);

      container.appendChild(card);
    });
  }

  function renderQuestions(snapshot) {
    const container = document.getElementById("questions-container");
    clearEl(container);
    const questions = snapshot.questions || [];

    questions.forEach(function (q) {
      const card = el("article", "question-card");

      const header = el("div", "question-header");
      const titleBox = el("div");
      titleBox.appendChild(el("div", "question-id", q.id));
      titleBox.appendChild(el("h3", "question-title", q.title));
      header.appendChild(titleBox);

      const statusStack = el("div", "question-status-stack");
      const evClass = EVIDENCE_BADGE_CLASS[q.evidence_state] || "badge-slate";
      statusStack.appendChild(el("span", "badge " + evClass, q.evidence_state));
      if (q.research_classification && CLASSIFICATION_LABELS[q.research_classification]) {
        statusStack.appendChild(
          el("span", "badge badge-purple", CLASSIFICATION_LABELS[q.research_classification])
        );
      }
      if (q.branch_recommendation && RECOMMENDATION_LABELS[q.branch_recommendation]) {
        statusStack.appendChild(
          el(
            "span",
            "badge " + (RECOMMENDATION_BADGE_CLASS[q.branch_recommendation] || "badge-slate"),
            "Rec: " + RECOMMENDATION_LABELS[q.branch_recommendation]
          )
        );
      }
      statusStack.appendChild(
        el(
          "span",
          "completion-counter",
          (q.completed_experiment_count || 0) + " completed / " + (q.total_experiment_count || 0) + " tracked"
        )
      );
      header.appendChild(statusStack);
      card.appendChild(header);

      card.appendChild(el("p", "question-prompt", q.plain_english_question));
      card.appendChild(el("p", "question-summary", q.summary));

      const evCols = el("div", "evidence-columns");
      [
        ["Supporting Evidence", q.supporting_evidence || [], "No confirmed supporting evidence yet."],
        ["Contradictory / Negative Evidence", q.contradictory_evidence || [], "None recorded."],
        ["Unresolved Questions", q.unresolved_questions || [], "None open."],
      ].forEach(function (spec) {
        const box = el("div", "evidence-box");
        box.appendChild(el("h4", null, spec[0]));
        if (spec[1].length === 0) {
          box.appendChild(el("p", "empty-note", spec[2]));
        } else {
          const ul = el("ul");
          spec[1].forEach(function (line) {
            ul.appendChild(el("li", null, line));
          });
          box.appendChild(ul);
        }
        evCols.appendChild(box);
      });
      card.appendChild(evCols);

      if (q.open_tests && q.open_tests.length > 0) {
        const foot = el("div", "question-status-stack");
        foot.appendChild(el("span", "change-meta", "Open tests:"));
        q.open_tests.forEach(function (t) {
          foot.appendChild(el("span", "badge badge-purple", t));
        });
        card.appendChild(foot);
      }

      if (
        (Array.isArray(q.prior_art) && q.prior_art.length > 0) ||
        q.differentiation ||
        q.recommendation_rationale
      ) {
        const det = document.createElement("details");
        det.className = "disclosure";
        det.appendChild(el("summary", null, "Prior art, differentiation & branch recommendation"));
        const body = el("div", "prior-art-body");
        if (q.differentiation) {
          const p = el("p", "prior-art-note");
          p.appendChild(el("strong", null, "Differentiation / adaptation: "));
          p.appendChild(document.createTextNode(q.differentiation));
          body.appendChild(p);
        }
        if (q.recommendation_rationale) {
          const p = el("p", "prior-art-note");
          p.appendChild(el("strong", null, "Why this recommendation: "));
          p.appendChild(document.createTextNode(q.recommendation_rationale));
          body.appendChild(p);
        }
        if (Array.isArray(q.prior_art) && q.prior_art.length > 0) {
          const ul = el("ul", "prior-art-list");
          q.prior_art.forEach(function (pa) {
            if (!pa || !pa.citation) return;
            const li = el("li", "prior-art-item");
            if (isSafeHttpUrl(pa.ref)) {
              const link = document.createElement("a");
              link.href = pa.ref.trim();
              link.target = "_blank";
              link.rel = "noopener noreferrer";
              link.textContent = pa.citation;
              li.appendChild(link);
            } else {
              li.appendChild(el("strong", null, pa.citation));
            }
            if (pa.overlap) {
              li.appendChild(document.createTextNode(" \u2014 " + pa.overlap));
            }
            ul.appendChild(li);
          });
          body.appendChild(ul);
        }
        det.appendChild(body);
        card.appendChild(det);
      }

      container.appendChild(card);
    });
  }

  function renderNodeInspector(node) {
    const placeholder = document.getElementById("inspector-placeholder");
    const body = document.getElementById("inspector-body");
    placeholder.classList.add("hidden");
    body.classList.remove("hidden");
    clearEl(body);

    body.appendChild(el("h3", null, node.title || node.id));

    const badges = el("div", "inspector-badges");
    badges.appendChild(el("span", "badge badge-cyan", node.question_id || "general"));
    badges.appendChild(
      el("span", "badge " + (STATUS_BADGE_CLASS[node.status] || "badge-slate"), node.status)
    );
    badges.appendChild(el("span", "badge badge-slate", node.kind));
    if (node.variant_class) {
      badges.appendChild(el("span", "badge badge-purple", node.variant_class));
    }
    if (node.research_classification && CLASSIFICATION_LABELS[node.research_classification]) {
      badges.appendChild(
        el("span", "badge badge-purple", CLASSIFICATION_LABELS[node.research_classification])
      );
    }
    if (node.branch_recommendation && RECOMMENDATION_LABELS[node.branch_recommendation]) {
      badges.appendChild(
        el(
          "span",
          "badge " + (RECOMMENDATION_BADGE_CLASS[node.branch_recommendation] || "badge-slate"),
          "Rec: " + RECOMMENDATION_LABELS[node.branch_recommendation]
        )
      );
    }
    if (!node._isCluster) {
      const prov = node.reconstructed_context
        ? "reconstructed"
        : node.provenance_status || "unknown";
      if (prov === "reconstructed") {
        badges.appendChild(el("span", "badge badge-amber", "Reconstructed context"));
      } else if (prov === "preregistered") {
        badges.appendChild(el("span", "badge badge-emerald", "Preregistered"));
      } else if (prov === "inferred") {
        badges.appendChild(el("span", "badge badge-cyan", "Inferred from ledger"));
      } else {
        badges.appendChild(el("span", "badge badge-slate", "Provenance unknown"));
      }
    }
    body.appendChild(badges);

    body.appendChild(el("p", null, node.plain_english_summary || ""));

    if (node._isCluster) {
      const sec = el("div", "inspector-section");
      sec.appendChild(el("h4", null, "Grouped Nodes"));
      const ul = el("ul", "criteria-list");
      (node._clusterMembers || []).forEach(function (m) {
        ul.appendChild(el("li", null, m.title + " (" + m.status + ")"));
      });
      sec.appendChild(ul);
      body.appendChild(sec);
      return;
    }

    const sections = [
      ["Hypothesis", node.hypothesis],
      ["Why Running / Context", node.why_running],
      ["What Changed", node.what_changed_plain],
      ["Expected Learning", node.expected_learning],
      ["Results", node.results],
      ["Interpretation", node.interpretation],
      ["Limitations", node.limitations],
      ["Next Action", node.next_action],
      ["Termination / Parking Reason", node.termination_reason],
    ];
    sections.forEach(function (pair) {
      if (!pair[1]) return;
      const sec = el("div", "inspector-section");
      sec.appendChild(el("h4", null, pair[0]));
      sec.appendChild(el("p", null, pair[1]));
      body.appendChild(sec);
    });

    if (node.decision_criteria) {
      const dcSec = el("div", "inspector-section");
      dcSec.appendChild(el("h4", null, "Decision Criteria"));
      const ul = el("ul", "criteria-list");
      ["continue", "reconsider", "stop"].forEach(function (k) {
        if (node.decision_criteria[k]) {
          const li = el("li");
          li.appendChild(el("strong", null, k + ": "));
          li.appendChild(document.createTextNode(node.decision_criteria[k]));
          ul.appendChild(li);
        }
      });
      dcSec.appendChild(ul);
      body.appendChild(dcSec);
    }

    if (node.compute) {
      const cSec = el("div", "inspector-section");
      cSec.appendChild(el("h4", null, "Compute & Ledger Telemetry"));
      const lines = [];
      if (node.compute.primary_metric_name) {
        lines.push(node.compute.primary_metric_name + " = " + node.compute.primary_score);
      }
      if (node.compute.total_tokens) {
        lines.push("Tokens: " + fmtNumber(node.compute.total_tokens));
      }
      if (node.compute.wall_s) {
        lines.push("Wall time: " + fmtDuration(node.compute.wall_s));
      }
      if (node.compute.git_sha) {
        lines.push("Commit: " + node.compute.git_sha);
      }
      cSec.appendChild(el("p", "mono", lines.join(" \u00b7 ") || "No numeric telemetry attached."));
      body.appendChild(cSec);
    }

    const provSec = el("div", "inspector-section");
    provSec.appendChild(el("h4", null, "Provenance & Artifacts"));
    const sources = node.reconstructed_from || [];
    if (node.reconstructed_context && sources.length > 0) {
      provSec.appendChild(
        el("p", null, "Reconstructed from: " + sources.join(", "))
      );
    }
    const arts = node.artifact_links || [];
    if (arts.length > 0) {
      provSec.appendChild(el("p", "mono", "Artifacts: " + arts.join(", ")));
    }
    body.appendChild(provSec);
  }

  function renderEdgeInspector(edge, nodesById) {
    const placeholder = document.getElementById("inspector-placeholder");
    const body = document.getElementById("inspector-body");
    placeholder.classList.add("hidden");
    body.classList.remove("hidden");
    clearEl(body);

    body.appendChild(el("h3", null, "Why did we take this branch?"));

    const badges = el("div", "inspector-badges");
    badges.appendChild(el("span", "badge badge-cyan", edge.branch_type || "follow_up"));
    const edgeProv = edge.reconstructed_context
      ? "reconstructed"
      : edge.provenance_status || "unknown";
    if (edgeProv === "reconstructed") {
      badges.appendChild(el("span", "badge badge-amber", "Reconstructed context"));
    } else if (edgeProv === "preregistered") {
      badges.appendChild(el("span", "badge badge-emerald", "Preregistered"));
    } else if (edgeProv === "inferred") {
      badges.appendChild(el("span", "badge badge-cyan", "Inferred from ledger"));
    } else {
      badges.appendChild(el("span", "badge badge-slate", "Provenance unknown"));
    }
    body.appendChild(badges);

    const srcNode = nodesById.get(edge.source);
    const dstNode = nodesById.get(edge.target);
    body.appendChild(
      el(
        "p",
        "change-meta",
        ((srcNode && srcNode.title) || edge.source) +
          " \u2192 " +
          ((dstNode && dstNode.title) || edge.target)
      )
    );
    body.appendChild(el("p", null, edge.label || ""));

    [
      ["Preceding Evidence", edge.preceding_evidence],
      ["Remaining Uncertainty", edge.remaining_uncertainty],
      ["Experimental Delta", edge.experimental_delta],
      ["Expected Learning", edge.expected_learning],
    ].forEach(function (pair) {
      const sec = el("div", "inspector-section");
      sec.appendChild(el("h4", null, pair[0]));
      sec.appendChild(el("p", null, pair[1] || "Not recorded."));
      body.appendChild(sec);
    });

    if (edge.reconstructed_from && edge.reconstructed_from.length > 0) {
      const prov = el("div", "inspector-section");
      prov.appendChild(el("h4", null, "Provenance Sources"));
      prov.appendChild(el("p", "mono", edge.reconstructed_from.join(", ")));
      body.appendChild(prov);
    }
  }

  function renderCompute(snapshot) {
    const container = document.getElementById("compute-container");
    clearEl(container);
    const tel = snapshot.telemetry || {};

    if (!tel.available) {
      container.appendChild(
        el(
          "div",
          "unavailable-box",
          "Telemetry unavailable \u2014 no live compute telemetry snapshot is attached to this static bundle. Pass --telemetry-json to compiler.py or connect a live cluster telemetry feed."
        )
      );
      return;
    }

    const wrap = el("div", "compute-grid");

    // 1. GPU / MIG Slices
    const sliceSub = el("div", "compute-subsection");
    sliceSub.appendChild(el("h3", null, "GPU / MIG Slices (" + (tel.slices || []).length + ")"));
    const sliceGrid = el("div", "slice-grid");
    (tel.slices || []).forEach(function (s) {
      const card = el("article", "compute-card");
      card.setAttribute("data-slice-status", String(s.status || "unknown"));

      const head = el("div", "compute-card-head");
      head.appendChild(el("span", "compute-card-title", s.name || s.id || "Slice"));
      const st = String(s.status || "").toLowerCase();
      let stLabel = "Unknown";
      let stClass = "badge-slate";
      if (st === "available") {
        stLabel = "Available";
        stClass = "badge-emerald";
      } else if (st === "idle_reserved") {
        stLabel = "Reserved (Idle)";
        stClass = "badge-amber";
      } else if (st === "active") {
        stLabel = "Active";
        stClass = "badge-cyan";
      }
      head.appendChild(el("span", "badge " + stClass, stLabel));
      card.appendChild(head);

      const utilPct = Number(s.utilization_pct || 0);
      const uLine = el("div", "metric-line");
      uLine.appendChild(el("span", null, "Utilization"));
      uLine.appendChild(el("strong", null, utilPct.toFixed(0) + "%"));
      card.appendChild(uLine);
      const uBar = document.createElement("progress");
      uBar.className = "meter " + (utilPct > 85 ? "meter-emerald" : "");
      uBar.max = 100;
      uBar.value = Math.max(0, Math.min(100, utilPct));
      card.appendChild(uBar);

      const usedGb = Number(s.vram_used_gb || 0);
      const totalGb = Math.max(1, Number(s.vram_total_gb || 1));
      const freeGb = Math.max(0, totalGb - usedGb);
      const vLine = el("div", "metric-line");
      vLine.appendChild(el("span", null, "VRAM"));
      vLine.appendChild(
        el("strong", null, usedGb.toFixed(1) + " / " + totalGb.toFixed(1) + " GB (" + freeGb.toFixed(1) + " GB free)")
      );
      card.appendChild(vLine);
      const vBar = document.createElement("progress");
      vBar.className = "meter meter-amber";
      vBar.max = totalGb;
      vBar.value = Math.max(0, Math.min(totalGb, usedGb));
      card.appendChild(vBar);

      if (s.workload || s.reservation_reason) {
        card.appendChild(
          el("span", "change-meta", s.workload || s.reservation_reason)
        );
      }
      sliceGrid.appendChild(card);
    });
    sliceSub.appendChild(sliceGrid);
    wrap.appendChild(sliceSub);

    // 2. Host Nodes CPU / RAM
    if ((tel.nodes || []).length > 0) {
      const nodeSub = el("div", "compute-subsection");
      nodeSub.appendChild(el("h3", null, "Compute Nodes (" + tel.nodes.length + ")"));
      const nodeGrid = el("div", "node-grid");
      tel.nodes.forEach(function (n) {
        const card = el("article", "compute-card");
        const head = el("div", "compute-card-head");
        head.appendChild(el("span", "compute-card-title", n.name || "Node"));
        head.appendChild(el("span", "badge badge-slate", n.role || "worker"));
        card.appendChild(head);

        const cpuPct = Number(n.cpu_pct || 0);
        const cLine = el("div", "metric-line");
        cLine.appendChild(el("span", null, "CPU"));
        cLine.appendChild(el("strong", null, cpuPct.toFixed(0) + "%"));
        card.appendChild(cLine);
        const cBar = document.createElement("progress");
        cBar.className = "meter";
        cBar.max = 100;
        cBar.value = Math.max(0, Math.min(100, cpuPct));
        card.appendChild(cBar);

        const ramUsed = Number(n.ram_used_gb || 0);
        const ramTotal = Math.max(1, Number(n.ram_total_gb || 1));
        const rLine = el("div", "metric-line");
        rLine.appendChild(el("span", null, "RAM"));
        rLine.appendChild(el("strong", null, ramUsed.toFixed(1) + " / " + ramTotal.toFixed(1) + " GB"));
        card.appendChild(rLine);
        const rBar = document.createElement("progress");
        rBar.className = "meter meter-emerald";
        rBar.max = ramTotal;
        rBar.value = Math.max(0, Math.min(ramTotal, ramUsed));
        card.appendChild(rBar);
        nodeGrid.appendChild(card);
      });
      nodeSub.appendChild(nodeGrid);
      wrap.appendChild(nodeSub);
    }

    // 3. Active Workloads
    const wlSub = el("div", "compute-subsection");
    wlSub.appendChild(el("h3", null, "Active Workloads (" + (tel.workloads || []).length + ")"));
    if ((tel.workloads || []).length === 0) {
      wlSub.appendChild(el("p", "empty-note", "No active workloads reported."));
    } else {
      const wlGrid = el("div", "workload-grid");
      tel.workloads.forEach(function (w) {
        const card = el("article", "compute-card" + (w.stalled ? " stalled-card" : ""));
        const head = el("div", "compute-card-head");
        head.appendChild(el("span", "compute-card-title", w.name || w.id));
        head.appendChild(
          el(
            "span",
            "badge " + (w.stalled ? "badge-crimson" : "badge-cyan"),
            w.stalled ? "STALLED" : w.kind || "running"
          )
        );
        card.appendChild(head);
        card.appendChild(
          el(
            "span",
            "change-meta",
            "Runtime: " + fmtDuration(w.runtime_s) + " \u00b7 ETA: " + fmtDuration(w.eta_s)
          )
        );
        if (w.depends_on) {
          card.appendChild(el("span", "change-meta", "Depends on: " + w.depends_on));
        }
        if (w.stall_reason) {
          card.appendChild(el("p", "exception-reason", w.stall_reason));
        }
        wlGrid.appendChild(card);
      });
      wlSub.appendChild(wlGrid);
    }
    wrap.appendChild(wlSub);

    // 4. Queued Eligible Jobs
    const qSub = el("div", "compute-subsection");
    qSub.appendChild(el("h3", null, "Queued Eligible Jobs (" + (tel.queued_jobs || []).length + ")"));
    if ((tel.queued_jobs || []).length === 0) {
      qSub.appendChild(el("p", "empty-note", "No queued jobs reported."));
    } else {
      const qGrid = el("div", "workload-grid");
      tel.queued_jobs.forEach(function (j) {
        const card = el("article", "compute-card");
        const head = el("div", "compute-card-head");
        head.appendChild(el("span", "compute-card-title", j.name || j.id));
        head.appendChild(el("span", "badge badge-amber", j.status || "queued"));
        card.appendChild(head);
        if (j.required_resource) {
          card.appendChild(el("span", "change-meta", "Requires: " + j.required_resource));
        }
        if (j.depends_on) {
          card.appendChild(el("span", "change-meta", "Depends on: " + j.depends_on));
        }
        qGrid.appendChild(card);
      });
      qSub.appendChild(qGrid);
    }
    wrap.appendChild(qSub);

    container.appendChild(wrap);
  }

  async function init() {
    const loadErr = document.getElementById("load-error");
    let snapshot;
    try {
      snapshot = await fetchSnapshot();
    } catch (err) {
      loadErr.textContent = "Failed to load dashboard snapshot: " + String(err);
      loadErr.classList.remove("hidden");
      return;
    }

    let visitState = loadVisitState();
    let windowKey = "since_last_visit";
    let collapsedByQuestion = false;

    const nodesById = new Map((snapshot.nodes || []).map(function (n) { return [n.id, n]; }));
    const questionsById = new Map((snapshot.questions || []).map(function (q) { return [q.id, q]; }));

    // Populate question filter options.
    const qFilter = document.getElementById("dag-question-filter");
    (snapshot.questions || []).forEach(function (q) {
      const opt = document.createElement("option");
      opt.value = q.id;
      opt.textContent = q.id + " \u2014 " + q.title;
      qFilter.appendChild(opt);
    });

    const dag = window.ResearchDAG.create({
      svg: document.getElementById("dag-svg"),
      mobileList: document.getElementById("dag-mobile-list"),
      onSelectNode: renderNodeInspector,
      onSelectEdge: function (edge) {
        renderEdgeInspector(edge, nodesById);
      },
    });

    function redrawDAG() {
      const qVal = qFilter.value;
      const statusVal = document.getElementById("dag-status-filter").value;
      const highlightChanged = document.getElementById("dag-highlight-changed").checked;
      const showUnexplored = document.getElementById("dag-show-unexplored").checked;

      const filteredNodes = (snapshot.nodes || []).filter(function (n) {
        if (qVal !== "all" && n.question_id !== qVal) return false;
        if (statusVal !== "all" && n.status !== statusVal) return false;
        if (!showUnexplored && n.unexplored) return false;
        return true;
      });
      const visibleIds = new Set(filteredNodes.map(function (n) { return n.id; }));
      const filteredEdges = (snapshot.edges || []).filter(function (e) {
        return visibleIds.has(e.source) && visibleIds.has(e.target);
      });

      const cutoffMs = computeWindowCutoff(windowKey, snapshot, visitState);
      const changedNodeIds = getChangedNodeIds(snapshot, visitState, cutoffMs);

      dag.render({
        nodes: filteredNodes,
        edges: filteredEdges,
        changedNodeIds: changedNodeIds,
        highlightChanged: highlightChanged,
        collapsedByQuestion: collapsedByQuestion,
        questionsById: questionsById,
      });
    }

    function redrawAll() {
      renderHeaderFreshness(snapshot);
      renderExceptions(snapshot);
      renderChanges(snapshot, visitState, windowKey);
      renderActiveExperiments(snapshot);
      renderQuestions(snapshot);
      redrawDAG();
      renderCompute(snapshot);
    }

    document.getElementById("window-select").addEventListener("change", function (ev) {
      windowKey = ev.target.value;
      renderChanges(snapshot, visitState, windowKey);
      redrawDAG();
    });

    document.getElementById("mark-caught-up-btn").addEventListener("click", function () {
      visitState = saveVisitState(snapshot);
      renderChanges(snapshot, visitState, windowKey);
      redrawDAG();
    });

    qFilter.addEventListener("change", redrawDAG);
    document.getElementById("dag-status-filter").addEventListener("change", redrawDAG);
    document.getElementById("dag-highlight-changed").addEventListener("change", redrawDAG);
    document.getElementById("dag-show-unexplored").addEventListener("change", redrawDAG);

    const collapseBtn = document.getElementById("dag-collapse-btn");
    collapseBtn.addEventListener("click", function () {
      collapsedByQuestion = !collapsedByQuestion;
      collapseBtn.textContent = collapsedByQuestion ? "Expand all nodes" : "Collapse by question";
      redrawDAG();
    });

    document.getElementById("dag-zoom-in-btn").addEventListener("click", dag.zoomIn);
    document.getElementById("dag-zoom-out-btn").addEventListener("click", dag.zoomOut);
    document.getElementById("dag-zoom-reset-btn").addEventListener("click", dag.resetView);

    redrawAll();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
