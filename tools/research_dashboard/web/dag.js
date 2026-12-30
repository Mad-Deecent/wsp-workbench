/* Pure-SVG deterministic layered DAG renderer (zero external deps, strict CSP safe). */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const NODE_W = 224;
  const NODE_H = 74;
  const COL_GAP = 72;
  const ROW_GAP = 26;
  const PAD_X = 34;
  const PAD_Y = 34;

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (attrs[k] !== undefined && attrs[k] !== null) {
          el.setAttribute(k, String(attrs[k]));
        }
      });
    }
    if (text !== undefined && text !== null) {
      el.textContent = String(text);
    }
    return el;
  }

  function truncate(str, maxLen) {
    const s = String(str || "");
    return s.length > maxLen ? s.slice(0, maxLen - 1) + "\u2026" : s;
  }

  function computeLayers(nodes, edges) {
    const idSet = new Set(nodes.map(function (n) { return n.id; }));
    const inDeg = new Map();
    const outAdj = new Map();
    const inAdj = new Map();

    nodes.forEach(function (n) {
      inDeg.set(n.id, 0);
      outAdj.set(n.id, []);
      inAdj.set(n.id, []);
    });

    edges.forEach(function (e) {
      if (!idSet.has(e.source) || !idSet.has(e.target) || e.source === e.target) {
        return;
      }
      outAdj.get(e.source).push(e.target);
      inAdj.get(e.target).push(e.source);
      inDeg.set(e.target, (inDeg.get(e.target) || 0) + 1);
    });

    // Deterministic Kahn topological order.
    const queue = [];
    nodes
      .slice()
      .sort(function (a, b) { return a.id.localeCompare(b.id); })
      .forEach(function (n) {
        if ((inDeg.get(n.id) || 0) === 0) {
          queue.push(n.id);
        }
      });

    const topo = [];
    const seen = new Set();
    while (queue.length > 0) {
      queue.sort();
      const cur = queue.shift();
      if (seen.has(cur)) continue;
      seen.add(cur);
      topo.push(cur);
      (outAdj.get(cur) || []).forEach(function (nxt) {
        const d = (inDeg.get(nxt) || 1) - 1;
        inDeg.set(nxt, d);
        if (d === 0) queue.push(nxt);
      });
    }
    // Fallback for any cycle-like remnants.
    nodes.forEach(function (n) {
      if (!seen.has(n.id)) topo.push(n.id);
    });

    // Longest-path layering from roots.
    const depth = new Map();
    topo.forEach(function (id) {
      const parents = inAdj.get(id) || [];
      let d = 0;
      parents.forEach(function (p) {
        const pd = depth.has(p) ? depth.get(p) : 0;
        if (pd + 1 > d) d = pd + 1;
      });
      depth.set(id, d);
    });

    const layers = new Map();
    topo.forEach(function (id) {
      const d = depth.get(id) || 0;
      if (!layers.has(d)) layers.set(d, []);
      layers.get(d).push(id);
    });

    // Deterministic ordering within each layer: question_id, barycenter of parents, id.
    const nodeMap = new Map(nodes.map(function (n) { return [n.id, n]; }));
    const rowIndex = new Map();
    const sortedDepths = Array.from(layers.keys()).sort(function (a, b) { return a - b; });

    sortedDepths.forEach(function (d) {
      const ids = layers.get(d);
      ids.sort(function (a, b) {
        const na = nodeMap.get(a);
        const nb = nodeMap.get(b);
        const qa = String((na && na.question_id) || "");
        const qb = String((nb && nb.question_id) || "");
        if (qa !== qb) return qa.localeCompare(qb);

        const pa = inAdj.get(a) || [];
        const pb = inAdj.get(b) || [];
        const ba = pa.length
          ? pa.reduce(function (acc, p) { return acc + (rowIndex.get(p) || 0); }, 0) / pa.length
          : 0;
        const bb = pb.length
          ? pb.reduce(function (acc, p) { return acc + (rowIndex.get(p) || 0); }, 0) / pb.length
          : 0;
        if (ba !== bb) return ba - bb;
        return a.localeCompare(b);
      });
      ids.forEach(function (id, idx) {
        rowIndex.set(id, idx);
      });
    });

    const positions = new Map();
    let maxW = 600;
    let maxH = 420;
    sortedDepths.forEach(function (d) {
      const ids = layers.get(d);
      ids.forEach(function (id, idx) {
        const x = PAD_X + d * (NODE_W + COL_GAP);
        const y = PAD_Y + idx * (NODE_H + ROW_GAP);
        positions.set(id, { x: x, y: y, w: NODE_W, h: NODE_H });
        if (x + NODE_W + PAD_X > maxW) maxW = x + NODE_W + PAD_X;
        if (y + NODE_H + PAD_Y > maxH) maxH = y + NODE_H + PAD_Y;
      });
    });

    return { positions: positions, width: maxW, height: maxH };
  }

  function createDAGController(options) {
    const svg = options.svg;
    const mobileList = options.mobileList;
    const onSelectNode = options.onSelectNode || function () {};
    const onSelectEdge = options.onSelectEdge || function () {};

    let scale = 1;
    let tx = 0;
    let ty = 0;
    let isPanning = false;
    let panStartX = 0;
    let panStartY = 0;
    let viewportGroup = null;
    let selectedKind = null;
    let selectedId = null;

    function applyTransform() {
      if (viewportGroup) {
        viewportGroup.setAttribute(
          "transform",
          "translate(" + tx.toFixed(1) + " " + ty.toFixed(1) + ") scale(" + scale.toFixed(3) + ")"
        );
      }
    }

    svg.addEventListener("pointerdown", function (ev) {
      if (ev.target && ev.target.closest && ev.target.closest("[data-interactive='true']")) {
        return;
      }
      isPanning = true;
      panStartX = ev.clientX - tx;
      panStartY = ev.clientY - ty;
      svg.classList.add("panning");
    });

    window.addEventListener("pointermove", function (ev) {
      if (!isPanning) return;
      tx = ev.clientX - panStartX;
      ty = ev.clientY - panStartY;
      applyTransform();
    });

    window.addEventListener("pointerup", function () {
      if (!isPanning) return;
      isPanning = false;
      svg.classList.remove("panning");
    });

    function clearSelectionClasses() {
      svg.querySelectorAll(".selected").forEach(function (el) {
        el.classList.remove("selected");
      });
      if (mobileList) {
        mobileList.querySelectorAll(".selected").forEach(function (el) {
          el.classList.remove("selected");
        });
      }
    }

    function render(state) {
      const nodes = state.nodes || [];
      const edges = state.edges || [];
      const changedIds = state.changedNodeIds || new Set();
      const highlightChanged = Boolean(state.highlightChanged);
      const collapsed = Boolean(state.collapsedByQuestion);
      const questionsById = state.questionsById || new Map();

      while (svg.firstChild) {
        svg.removeChild(svg.firstChild);
      }

      let renderNodes = nodes;
      let renderEdges = edges;

      if (collapsed) {
        const grouped = new Map();
        nodes.forEach(function (n) {
          const qid = n.question_id || "OTHER";
          if (!grouped.has(qid)) grouped.set(qid, []);
          grouped.get(qid).push(n);
        });
        renderNodes = Array.from(grouped.keys())
          .sort()
          .map(function (qid) {
            const members = grouped.get(qid);
            const q = questionsById.get(qid);
            const hasRunning = members.some(function (m) { return m.status === "running"; });
            return {
              id: "cluster-" + qid,
              kind: "cluster",
              status: hasRunning ? "running" : "completed",
              question_id: qid,
              title: qid + ": " + ((q && q.title) || qid),
              plain_english_summary: members.length + " nodes grouped under " + qid + ".",
              _clusterMembers: members,
              _isCluster: true,
            };
          });
        const edgeSeen = new Set();
        renderEdges = [];
        const nodeToCluster = new Map();
        nodes.forEach(function (n) {
          nodeToCluster.set(n.id, "cluster-" + (n.question_id || "OTHER"));
        });
        edges.forEach(function (e) {
          const cs = nodeToCluster.get(e.source);
          const ct = nodeToCluster.get(e.target);
          if (!cs || !ct || cs === ct) return;
          const k = cs + "->" + ct;
          if (edgeSeen.has(k)) return;
          edgeSeen.add(k);
          renderEdges.push({
            id: "cluster-edge-" + k,
            source: cs,
            target: ct,
            branch_type: e.branch_type,
            label: e.label,
            preceding_evidence: e.preceding_evidence,
            remaining_uncertainty: e.remaining_uncertainty,
            experimental_delta: e.experimental_delta,
            expected_learning: e.expected_learning,
            reconstructed_context: e.reconstructed_context,
            reconstructed_from: e.reconstructed_from || [],
          });
        });
      }

      const layout = computeLayers(renderNodes, renderEdges);
      svg.setAttribute("viewBox", "0 0 " + layout.width + " " + layout.height);

      const defs = svgEl("defs");
      const marker = svgEl("marker", {
        id: "dag-arrow",
        viewBox: "0 0 10 10",
        refX: "8.5",
        refY: "5",
        markerWidth: "6",
        markerHeight: "6",
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "#6e7681" }));
      defs.appendChild(marker);

      const markerActive = svgEl("marker", {
        id: "dag-arrow-active",
        viewBox: "0 0 10 10",
        refX: "8.5",
        refY: "5",
        markerWidth: "6",
        markerHeight: "6",
        orient: "auto-start-reverse",
      });
      markerActive.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "#58a6ff" }));
      defs.appendChild(markerActive);
      svg.appendChild(defs);

      viewportGroup = svgEl("g", { class: "dag-viewport" });
      applyTransform();
      svg.appendChild(viewportGroup);

      const edgesLayer = svgEl("g", { class: "dag-edges-layer" });
      const nodesLayer = svgEl("g", { class: "dag-nodes-layer" });
      viewportGroup.appendChild(edgesLayer);
      viewportGroup.appendChild(nodesLayer);

      // Draw edges.
      renderEdges.forEach(function (edge) {
        const src = layout.positions.get(edge.source);
        const dst = layout.positions.get(edge.target);
        if (!src || !dst) return;

        const x1 = src.x + src.w;
        const y1 = src.y + src.h / 2;
        const x2 = dst.x;
        const y2 = dst.y + dst.h / 2;
        const dx = Math.max(36, Math.abs(x2 - x1) * 0.45);
        const d =
          "M " + x1 + " " + y1 +
          " C " + (x1 + dx) + " " + y1 + ", " + (x2 - dx) + " " + y2 + ", " + x2 + " " + y2;

        const g = svgEl("g", {
          class:
            "dag-edge-group" +
            (selectedKind === "edge" && selectedId === edge.id ? " selected" : ""),
          "data-edge-id": edge.id,
          "data-interactive": "true",
          tabindex: "0",
          role: "button",
          "aria-label": "Edge: " + edge.label,
        });
        g.appendChild(
          svgEl("path", {
            class: "dag-edge-line branch-" + (edge.branch_type || "follow_up"),
            d: d,
            "marker-end": "url(#dag-arrow)",
          })
        );
        g.appendChild(svgEl("path", { class: "dag-edge-hit", d: d }));

        function selectThisEdge(ev) {
          if (ev) ev.stopPropagation();
          selectedKind = "edge";
          selectedId = edge.id;
          clearSelectionClasses();
          g.classList.add("selected");
          onSelectEdge(edge);
        }
        g.addEventListener("click", selectThisEdge);
        g.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            selectThisEdge(ev);
          }
        });
        edgesLayer.appendChild(g);
      });

      // Draw nodes.
      renderNodes.forEach(function (node) {
        const pos = layout.positions.get(node.id);
        if (!pos) return;
        const isChanged = highlightChanged && changedIds.has(node.id);
        const classes = [
          "dag-node-group",
          "kind-" + (node.kind || "experiment"),
          "status-" + (node.status || "proposed"),
        ];
        if (isChanged) classes.push("changed-highlight");
        if (selectedKind === "node" && selectedId === node.id) classes.push("selected");

        const g = svgEl("g", {
          class: classes.join(" "),
          transform: "translate(" + pos.x + " " + pos.y + ")",
          "data-node-id": node.id,
          "data-interactive": "true",
          tabindex: "0",
          role: "button",
          "aria-label": node.title,
        });

        const rx = node.kind === "hypothesis" ? 18 : node.kind === "finding" ? 10 : 6;
        g.appendChild(
          svgEl("rect", {
            class: node._isCluster ? "dag-cluster-bg" : "dag-node-bg",
            x: 0,
            y: 0,
            width: pos.w,
            height: pos.h,
            rx: rx,
            ry: rx,
          })
        );

        const kindTag = node._isCluster
          ? node.question_id + " (" + node._clusterMembers.length + " nodes)"
          : (node.question_id || "") + " \u00b7 " + (node.kind || "") + " \u00b7 " + (node.status || "");
        g.appendChild(svgEl("text", { class: "dag-node-meta", x: 12, y: 19 }, truncate(kindTag, 32)));
        g.appendChild(svgEl("text", { class: "dag-node-title", x: 12, y: 39 }, truncate(node.title, 29)));

        const sub = node._isCluster
          ? "Click to inspect or uncollapse"
          : node.reconstructed_context || node.provenance_status === "reconstructed"
            ? "Reconstructed context"
            : node.unexplored
              ? "Unexplored branch"
              : node.provenance_status === "inferred"
                ? "Inferred from ledger"
                : node.provenance_status === "preregistered"
                  ? node.variant_class || "Preregistered"
                  : node.variant_class || "Provenance unknown";
        g.appendChild(svgEl("text", { class: "dag-node-meta", x: 12, y: 58 }, truncate(sub, 32)));

        function selectThisNode(ev) {
          if (ev) ev.stopPropagation();
          selectedKind = "node";
          selectedId = node.id;
          clearSelectionClasses();
          g.classList.add("selected");
          onSelectNode(node);
        }
        g.addEventListener("click", selectThisNode);
        g.addEventListener("keydown", function (ev) {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            selectThisNode(ev);
          }
        });
        nodesLayer.appendChild(g);
      });

      // Mobile accessible list fallback (nodes + edges clickable on narrow screens).
      if (mobileList) {
        while (mobileList.firstChild) {
          mobileList.removeChild(mobileList.firstChild);
        }
        const nodesHeading = document.createElement("strong");
        nodesHeading.textContent = "Lineage Nodes (" + renderNodes.length + ")";
        mobileList.appendChild(nodesHeading);

        renderNodes.forEach(function (node) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "mobile-dag-item";
          btn.setAttribute("data-mobile-node-id", node.id);
          const title = document.createElement("strong");
          title.textContent = node.title;
          const meta = document.createElement("span");
          meta.className = "change-meta";
          meta.textContent =
            (node.question_id || "") + " \u00b7 " + node.kind + " \u00b7 " + node.status +
            (node.reconstructed_context ? " \u00b7 Reconstructed context" : "");
          btn.appendChild(title);
          btn.appendChild(meta);
          btn.addEventListener("click", function () {
            selectedKind = "node";
            selectedId = node.id;
            clearSelectionClasses();
            btn.classList.add("selected");
            onSelectNode(node);
          });
          mobileList.appendChild(btn);
        });

        const edgesHeading = document.createElement("strong");
        edgesHeading.textContent = "Branch Edges (" + renderEdges.length + ")";
        mobileList.appendChild(edgesHeading);

        renderEdges.forEach(function (edge) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "mobile-dag-item";
          btn.setAttribute("data-mobile-edge-id", edge.id);
          const title = document.createElement("strong");
          title.textContent = edge.label;
          const meta = document.createElement("span");
          meta.className = "change-meta";
          meta.textContent = edge.source + " \u2192 " + edge.target + " (" + edge.branch_type + ")";
          btn.appendChild(title);
          btn.appendChild(meta);
          btn.addEventListener("click", function () {
            selectedKind = "edge";
            selectedId = edge.id;
            clearSelectionClasses();
            btn.classList.add("selected");
            onSelectEdge(edge);
          });
          mobileList.appendChild(btn);
        });
      }
    }

    return {
      render: render,
      zoomIn: function () {
        scale = Math.min(2.4, scale * 1.18);
        applyTransform();
      },
      zoomOut: function () {
        scale = Math.max(0.45, scale / 1.18);
        applyTransform();
      },
      resetView: function () {
        scale = 1;
        tx = 0;
        ty = 0;
        applyTransform();
      },
    };
  }

  window.ResearchDAG = {
    create: createDAGController,
  };
})();
