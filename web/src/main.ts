import "./styles.css";
import {
	analyzeBasis2D,
	buildMicroWeb,
	computePCA2D,
	mat2MulVec,
	pageRankStep,
	projectPointsOntoAngle,
	runCanyonOptimizer,
	type Vec2,
} from "./mathEngine.ts";

// ---------------------------------------------------------------------------
// Theme & Tab Navigation
// ---------------------------------------------------------------------------
const rootEl = document.documentElement;
const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
rootEl.dataset.theme = prefersDark ? "dark" : "light";

function isDark(): boolean {
	return rootEl.dataset.theme === "dark";
}

function colors() {
	const dark = isDark();
	return {
		bg: dark ? "#141a29" : "#f8fafc",
		grid: dark ? "#273249" : "#e2e8f0",
		axis: dark ? "#64748b" : "#94a3b8",
		ink: dark ? "#f1f5f9" : "#0f172a",
		muted: dark ? "#94a3b8" : "#475569",
		blue: dark ? "#60a5fa" : "#2563eb",
		amber: dark ? "#fbbf24" : "#d97706",
		emerald: dark ? "#34d399" : "#059669",
		rose: dark ? "#f87171" : "#dc2626",
		violet: dark ? "#a78bfa" : "#7c3aed",
	};
}

function getEl<T extends HTMLElement>(id: string): T {
	const el = document.getElementById(id);
	if (!el) throw new Error(`Missing element #${id}`);
	return el as T;
}

function getCtx(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
	const ctx = canvas.getContext("2d");
	if (!ctx) throw new Error(`Failed to get 2D context for #${canvas.id}`);
	return ctx;
}

function setMetrics(container: HTMLElement, rows: readonly [string, string][]): void {
	container.innerHTML = rows
		.map(
			([k, v]) =>
				`<div class="metric-line"><span class="metric-key">${k}</span><span class="metric-val">${v}</span></div>`,
		)
		.join("");
}

function drawArrow(
	ctx: CanvasRenderingContext2D,
	x0: number,
	y0: number,
	x1: number,
	y1: number,
	color: string,
	width = 2.6,
	label?: string,
): void {
	const angle = Math.atan2(y1 - y0, x1 - x0);
	const head = 10;
	ctx.save();
	ctx.strokeStyle = color;
	ctx.fillStyle = color;
	ctx.lineWidth = width;
	ctx.beginPath();
	ctx.moveTo(x0, y0);
	ctx.lineTo(x1, y1);
	ctx.stroke();

	ctx.beginPath();
	ctx.moveTo(x1, y1);
	ctx.lineTo(x1 - head * Math.cos(angle - 0.45), y1 - head * Math.sin(angle - 0.45));
	ctx.lineTo(x1 - head * Math.cos(angle + 0.45), y1 - head * Math.sin(angle + 0.45));
	ctx.closePath();
	ctx.fill();

	if (label) {
		ctx.font = "bold 13px ui-monospace, monospace";
		ctx.fillText(label, x1 + 8, y1 - 6);
	}
	ctx.restore();
}

// ---------------------------------------------------------------------------
// SANDBOX 1: Basis, Gram-Schmidt & Mirror Reflection Bear
// ---------------------------------------------------------------------------
const basisCanvas = getEl<HTMLCanvasElement>("basis-canvas");
const basisCtx = getCtx(basisCanvas);
const basisMetrics = getEl<HTMLElement>("basis-metrics");
const showGsInput = getEl<HTMLInputElement>("basis-show-gs");
const showBearInput = getEl<HTMLInputElement>("basis-show-bear");

let b1: Vec2 = { x: 1.4, y: 2.1 };
let b2: Vec2 = { x: -1.2, y: 1.9 };
let dragTarget: "b1" | "b2" | null = null;

function basisToScreen(v: Vec2): Vec2 {
	const cx = basisCanvas.width / 2;
	const cy = basisCanvas.height / 2;
	const scale = 68;
	return { x: cx + v.x * scale, y: cy - v.y * scale };
}

function screenToBasis(px: number, py: number): Vec2 {
	const cx = basisCanvas.width / 2;
	const cy = basisCanvas.height / 2;
	const scale = 68;
	return { x: (px - cx) / scale, y: (cy - py) / scale };
}

function pandaPolygon(cx: number, cy: number, rx: number, ry: number, steps = 28): Vec2[] {
	const pts: Vec2[] = [];
	for (let i = 0; i < steps; i++) {
		const a = (i / steps) * Math.PI * 2;
		pts.push({ x: cx + rx * Math.cos(a), y: cy + ry * Math.sin(a) });
	}
	return pts;
}

const bearParts = {
	head: pandaPolygon(1.8, 0.9, 0.52, 0.48),
	earL: pandaPolygon(1.4, 1.28, 0.18, 0.18),
	earR: pandaPolygon(2.2, 1.28, 0.18, 0.18),
	eyeL: pandaPolygon(1.62, 0.98, 0.11, 0.09),
	eyeR: pandaPolygon(1.98, 0.98, 0.11, 0.09),
	nose: pandaPolygon(1.8, 0.78, 0.08, 0.05),
};

function renderBasisLab(): void {
	const c = colors();
	const w = basisCanvas.width;
	const h = basisCanvas.height;
	basisCtx.fillStyle = c.bg;
	basisCtx.fillRect(0, 0, w, h);

	// Coordinate grid
	basisCtx.strokeStyle = c.grid;
	basisCtx.lineWidth = 1;
	for (let x = -4; x <= 4; x++) {
		const p = basisToScreen({ x, y: 0 });
		basisCtx.beginPath();
		basisCtx.moveTo(p.x, 0);
		basisCtx.lineTo(p.x, h);
		basisCtx.stroke();
	}
	for (let y = -3; y <= 3; y++) {
		const p = basisToScreen({ x: 0, y });
		basisCtx.beginPath();
		basisCtx.moveTo(0, p.y);
		basisCtx.lineTo(w, p.y);
		basisCtx.stroke();
	}

	const origin = basisToScreen({ x: 0, y: 0 });
	basisCtx.strokeStyle = c.axis;
	basisCtx.lineWidth = 1.4;
	basisCtx.beginPath();
	basisCtx.moveTo(0, origin.y);
	basisCtx.lineTo(w, origin.y);
	basisCtx.moveTo(origin.x, 0);
	basisCtx.lineTo(origin.x, h);
	basisCtx.stroke();

	const res = analyzeBasis2D(b1, b2);

	// Parallelogram spanned by b1, b2 (visual determinant!)
	const p1 = basisToScreen(b1);
	const p2 = basisToScreen(b2);
	const p12 = basisToScreen({ x: b1.x + b2.x, y: b1.y + b2.y });
	basisCtx.fillStyle = res.isSingular ? "rgba(220,38,38,0.22)" : "rgba(37,99,235,0.12)";
	basisCtx.beginPath();
	basisCtx.moveTo(origin.x, origin.y);
	basisCtx.lineTo(p1.x, p1.y);
	basisCtx.lineTo(p12.x, p12.y);
	basisCtx.lineTo(p2.x, p2.y);
	basisCtx.closePath();
	basisCtx.fill();

	// Mirror axis line along e1
	const mNeg = basisToScreen({ x: -res.e1.x * 5, y: -res.e1.y * 5 });
	const mPos = basisToScreen({ x: res.e1.x * 5, y: res.e1.y * 5 });
	basisCtx.save();
	basisCtx.setLineDash([7, 6]);
	basisCtx.strokeStyle = c.blue;
	basisCtx.lineWidth = 1.8;
	basisCtx.beginPath();
	basisCtx.moveTo(mNeg.x, mNeg.y);
	basisCtx.lineTo(mPos.x, mPos.y);
	basisCtx.stroke();
	basisCtx.restore();

	// Draw Panda Bear & Reflected Bear
	if (showBearInput.checked) {
		const drawPoly = (pts: Vec2[], fill: string, stroke: string, reflect: boolean) => {
			basisCtx.beginPath();
			pts.forEach((pt, idx) => {
				const world = reflect ? mat2MulVec(res.reflection, pt) : pt;
				const scr = basisToScreen(world);
				if (idx === 0) basisCtx.moveTo(scr.x, scr.y);
				else basisCtx.lineTo(scr.x, scr.y);
			});
			basisCtx.closePath();
			basisCtx.fillStyle = fill;
			basisCtx.fill();
			basisCtx.strokeStyle = stroke;
			basisCtx.lineWidth = 1.4;
			basisCtx.stroke();
		};
		for (const reflect of [false, true]) {
			const headFill = reflect ? "rgba(226,232,240,0.82)" : "#ffffff";
			const darkFill = reflect ? "rgba(30,41,59,0.72)" : "#1e293b";
			drawPoly(bearParts.earL, darkFill, darkFill, reflect);
			drawPoly(bearParts.earR, darkFill, darkFill, reflect);
			drawPoly(bearParts.head, headFill, "#0f172a", reflect);
			drawPoly(bearParts.eyeL, darkFill, darkFill, reflect);
			drawPoly(bearParts.eyeR, darkFill, darkFill, reflect);
			drawPoly(bearParts.nose, darkFill, darkFill, reflect);
		}
	}

	// Gram-Schmidt orthonormal frame
	if (showGsInput.checked) {
		const pe1 = basisToScreen(res.e1);
		const pe2 = basisToScreen(res.e2);
		drawArrow(basisCtx, origin.x, origin.y, pe1.x, pe1.y, c.emerald, 2.4, "e₁");
		drawArrow(basisCtx, origin.x, origin.y, pe2.x, pe2.y, c.violet, 2.4, "e₂");
	}

	// Draggable basis vectors
	drawArrow(basisCtx, origin.x, origin.y, p1.x, p1.y, c.blue, 3.2, "b₁");
	drawArrow(basisCtx, origin.x, origin.y, p2.x, p2.y, c.amber, 3.2, "b₂");
	for (const [pt, col] of [
		[p1, c.blue],
		[p2, c.amber],
	] as const) {
		basisCtx.beginPath();
		basisCtx.arc(pt.x, pt.y, 7, 0, Math.PI * 2);
		basisCtx.fillStyle = col;
		basisCtx.fill();
		basisCtx.strokeStyle = "#ffffff";
		basisCtx.lineWidth = 2;
		basisCtx.stroke();
	}

	setMetrics(basisMetrics, [
		["det(B) [Area]", res.determinant.toFixed(3)],
		[
			"Condition κ(B)",
			Number.isFinite(res.conditionNumber) ? res.conditionNumber.toFixed(2) : "∞ (Singular!)",
		],
		["Status", res.isSingular ? "Singular / Dependent" : "Full Rank (2D)"],
		["e₁ · e₂ (Ortho)", (res.e1.x * res.e2.x + res.e1.y * res.e2.y).toExponential(1)],
	]);
}

function getCanvasCoords(canvas: HTMLCanvasElement, evt: PointerEvent): Vec2 {
	const rect = canvas.getBoundingClientRect();
	return {
		x: ((evt.clientX - rect.left) / rect.width) * canvas.width,
		y: ((evt.clientY - rect.top) / rect.height) * canvas.height,
	};
}

basisCanvas.addEventListener("pointerdown", (evt) => {
	const pt = getCanvasCoords(basisCanvas, evt);
	const s1 = basisToScreen(b1);
	const s2 = basisToScreen(b2);
	const d1 = Math.hypot(pt.x - s1.x, pt.y - s1.y);
	const d2 = Math.hypot(pt.x - s2.x, pt.y - s2.y);
	if (d1 < 22) dragTarget = "b1";
	else if (d2 < 22) dragTarget = "b2";
});

basisCanvas.addEventListener("pointermove", (evt) => {
	if (!dragTarget) return;
	const world = screenToBasis(
		getCanvasCoords(basisCanvas, evt).x,
		getCanvasCoords(basisCanvas, evt).y,
	);
	if (dragTarget === "b1") b1 = world;
	else b2 = world;
	renderBasisLab();
});

window.addEventListener("pointerup", () => {
	dragTarget = null;
});

showGsInput.addEventListener("change", renderBasisLab);
showBearInput.addEventListener("change", renderBasisLab);
document.querySelectorAll<HTMLButtonElement>("[data-basis-preset]").forEach((btn) => {
	btn.addEventListener("click", () => {
		const key = btn.dataset.basisPreset;
		if (key === "mirror") {
			b1 = { x: 1.4, y: 2.1 };
			b2 = { x: -1.2, y: 1.9 };
		} else if (key === "shear") {
			b1 = { x: 2.0, y: 0.4 };
			b2 = { x: 1.6, y: 1.5 };
		} else if (key === "collinear") {
			b1 = { x: 2.0, y: 1.0 };
			b2 = { x: 1.95, y: 1.06 };
		} else {
			b1 = { x: 1.4, y: 1.4 };
			b2 = { x: -1.4, y: 1.4 };
		}
		renderBasisLab();
	});
});

// ---------------------------------------------------------------------------
// SANDBOX 2: PageRank & Geoff's Spider Trap
// ---------------------------------------------------------------------------
const prCanvas = getEl<HTMLCanvasElement>("pagerank-canvas");
const prCtx = getCtx(prCanvas);
const prMetrics = getEl<HTMLElement>("pr-metrics");
const prTrapInput = getEl<HTMLInputElement>("pr-trap");
const prDampingInput = getEl<HTMLInputElement>("pr-damping");
const prDampingVal = getEl<HTMLElement>("pr-damping-val");

let prWeb = buildMicroWeb(true);
let prRanks = new Array<number>(prWeb.names.length).fill(1 / prWeb.names.length);
let prIter = 0;
let prDiff = 1;

function resetPageRank(): void {
	prWeb = buildMicroWeb(prTrapInput.checked);
	prRanks = new Array<number>(prWeb.names.length).fill(1 / prWeb.names.length);
	prIter = 0;
	prDiff = 1;
	renderPageRankLab();
}

function renderPageRankLab(): void {
	const c = colors();
	const w = prCanvas.width;
	const h = prCanvas.height;
	prCtx.fillStyle = c.bg;
	prCtx.fillRect(0, 0, w, h);

	const n = prWeb.names.length;
	const cx = w * 0.44;
	const cy = h * 0.52;
	const radius = 155;
	const positions: Vec2[] = [];
	for (let i = 0; i < n; i++) {
		const a = -Math.PI / 2 + (i / n) * Math.PI * 2;
		positions.push({ x: cx + radius * Math.cos(a), y: cy + radius * Math.sin(a) });
	}

	// Draw directed links
	for (let src = 0; src < n; src++) {
		const p0 = positions[src];
		if (!p0) continue;
		const targets = prWeb.columns[src] ?? [];
		for (const dst of targets) {
			if (src === dst) {
				// Self-loop for Geoff's spider trap
				prCtx.strokeStyle = c.rose;
				prCtx.lineWidth = 2.4;
				prCtx.beginPath();
				prCtx.arc(p0.x - 24, p0.y - 24, 18, 0, Math.PI * 2);
				prCtx.stroke();
				continue;
			}
			const p1 = positions[dst];
			if (!p1) continue;
			const dx = p1.x - p0.x;
			const dy = p1.y - p0.y;
			const len = Math.hypot(dx, dy);
			const ux = dx / len;
			const uy = dy / len;
			const startX = p0.x + ux * 26;
			const startY = p0.y + uy * 26;
			const endX = p1.x - ux * 28;
			const endY = p1.y - uy * 28;
			drawArrow(prCtx, startX, startY, endX, endY, c.muted, 1.5);
		}
	}

	// Draw nodes sized by PageRank probability
	for (let i = 0; i < n; i++) {
		const pos = positions[i];
		if (!pos) continue;
		const score = prRanks[i] ?? 0;
		const r = 16 + Math.sqrt(score) * 34;
		const isTrap = i === 6;
		prCtx.beginPath();
		prCtx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
		prCtx.fillStyle = isTrap ? c.rose : c.blue;
		prCtx.fill();
		prCtx.strokeStyle = "#ffffff";
		prCtx.lineWidth = 2.2;
		prCtx.stroke();

		prCtx.fillStyle = "#ffffff";
		prCtx.font = "bold 12px ui-monospace, monospace";
		prCtx.textAlign = "center";
		prCtx.fillText(`${(score * 100).toFixed(1)}%`, pos.x, pos.y + 4);

		prCtx.fillStyle = c.ink;
		prCtx.font = "bold 12px Inter, sans-serif";
		prCtx.fillText(prWeb.names[i] ?? "", pos.x, pos.y + r + 15);
	}
	prCtx.textAlign = "left";

	// Right-side live bar chart
	const barX = w * 0.78;
	prCtx.fillStyle = c.muted;
	prCtx.font = "bold 11px Inter, sans-serif";
	prCtx.fillText("Surfers / 100", barX, 26);
	for (let i = 0; i < n; i++) {
		const y = 44 + i * 54;
		const score = prRanks[i] ?? 0;
		prCtx.fillStyle = c.ink;
		prCtx.font = "11px Inter, sans-serif";
		prCtx.fillText(prWeb.names[i] ?? "", barX, y);
		prCtx.fillStyle = i === 6 ? c.rose : c.emerald;
		prCtx.fillRect(barX, y + 6, Math.min(120, score * 120), 14);
	}

	const topIdx = prRanks.indexOf(Math.max(...prRanks));
	setMetrics(prMetrics, [
		["Iteration", `${prIter}`],
		["L1 Residual ||Δr||₁", prDiff.toExponential(2)],
		["Top Website", `${prWeb.names[topIdx]} (${((prRanks[topIdx] ?? 0) * 100).toFixed(1)}%)`],
		["Damping d", Number(prDampingInput.value).toFixed(2)],
	]);
}

getEl<HTMLButtonElement>("pr-step").addEventListener("click", () => {
	const d = Number(prDampingInput.value);
	const out = pageRankStep(prWeb, prRanks, d);
	prRanks = out.next;
	prDiff = out.l1Diff;
	prIter += 1;
	renderPageRankLab();
});

getEl<HTMLButtonElement>("pr-converge").addEventListener("click", () => {
	const d = Number(prDampingInput.value);
	for (let k = 0; k < 50; k++) {
		const out = pageRankStep(prWeb, prRanks, d);
		prRanks = out.next;
		prDiff = out.l1Diff;
		prIter += 1;
	}
	renderPageRankLab();
});

getEl<HTMLButtonElement>("pr-reset").addEventListener("click", resetPageRank);
prTrapInput.addEventListener("change", resetPageRank);
prDampingInput.addEventListener("input", () => {
	prDampingVal.textContent = Number(prDampingInput.value).toFixed(2);
	resetPageRank();
});

// ---------------------------------------------------------------------------
// SANDBOX 3: Gradient Descent Canyon Race
// ---------------------------------------------------------------------------
const canyonCanvas = getEl<HTMLCanvasElement>("canyon-canvas");
const canyonCtx = getCtx(canyonCanvas);
const canyonMetrics = getEl<HTMLElement>("canyon-metrics");
const canyonLrInput = getEl<HTMLInputElement>("canyon-lr");
const canyonCurvInput = getEl<HTMLInputElement>("canyon-curv");
const canyonLrVal = getEl<HTMLElement>("canyon-lr-val");
const canyonCurvVal = getEl<HTMLElement>("canyon-curv-val");

let canyonStart: Vec2 = { x: -3.4, y: 1.85 };

function canyonToScreen(p: Vec2): Vec2 {
	const cx = canyonCanvas.width / 2;
	const cy = canyonCanvas.height / 2;
	return { x: cx + p.x * 74, y: cy - p.y * 74 };
}

function screenToCanyon(px: number, py: number): Vec2 {
	const cx = canyonCanvas.width / 2;
	const cy = canyonCanvas.height / 2;
	return { x: (px - cx) / 74, y: (cy - py) / 74 };
}

function renderCanyonLab(): void {
	const c = colors();
	const w = canyonCanvas.width;
	const h = canyonCanvas.height;
	const lr = Number(canyonLrInput.value);
	const curv = Number(canyonCurvInput.value);

	canyonCtx.fillStyle = c.bg;
	canyonCtx.fillRect(0, 0, w, h);

	const center = canyonToScreen({ x: 0, y: 0 });
	// Draw elliptical iso-loss contours L = 0.5*(x^2 + curv*y^2) = level
	for (const level of [0.2, 0.8, 2.0, 4.5, 8.0, 14.0, 22.0]) {
		const rx = Math.sqrt(2 * level) * 74;
		const ry = Math.sqrt((2 * level) / curv) * 74;
		canyonCtx.beginPath();
		canyonCtx.ellipse(center.x, center.y, rx, ry, 0, 0, Math.PI * 2);
		canyonCtx.strokeStyle = c.grid;
		canyonCtx.lineWidth = 1.4;
		canyonCtx.stroke();
	}

	const steps = 45;
	const sgd = runCanyonOptimizer(canyonStart, "sgd", lr, curv, steps);
	const mom = runCanyonOptimizer(canyonStart, "momentum", lr * 0.45, curv, steps);
	const adam = runCanyonOptimizer(canyonStart, "adam", lr, curv, steps);

	const drawTrace = (path: readonly Vec2[], stroke: string) => {
		canyonCtx.beginPath();
		path.forEach((pt, idx) => {
			const s = canyonToScreen(pt);
			if (idx === 0) canyonCtx.moveTo(s.x, s.y);
			else canyonCtx.lineTo(s.x, s.y);
		});
		canyonCtx.strokeStyle = stroke;
		canyonCtx.lineWidth = 2.6;
		canyonCtx.stroke();

		const lastPt = path.at(-1);
		if (lastPt) {
			const end = canyonToScreen(lastPt);
			canyonCtx.beginPath();
			canyonCtx.arc(end.x, end.y, 5, 0, Math.PI * 2);
			canyonCtx.fillStyle = stroke;
			canyonCtx.fill();
		}
	};

	drawTrace(sgd.path, c.rose);
	drawTrace(mom.path, c.amber);
	drawTrace(adam.path, c.emerald);

	// Minimum star & Start dot
	canyonCtx.fillStyle = c.ink;
	canyonCtx.beginPath();
	canyonCtx.arc(center.x, center.y, 6, 0, Math.PI * 2);
	canyonCtx.fill();

	const s0 = canyonToScreen(canyonStart);
	canyonCtx.fillStyle = "#ffffff";
	canyonCtx.strokeStyle = c.ink;
	canyonCtx.lineWidth = 2.5;
	canyonCtx.beginPath();
	canyonCtx.arc(s0.x, s0.y, 7, 0, Math.PI * 2);
	canyonCtx.fill();
	canyonCtx.stroke();

	// Legend
	canyonCtx.font = "bold 12px Inter, sans-serif";
	const legend: [string, string][] = [
		["● Steepest Descent (SGD)", c.rose],
		["● Polyak Momentum", c.amber],
		["● Adam (Adaptive)", c.emerald],
	];
	legend.forEach(([txt, col], idx) => {
		canyonCtx.fillStyle = col;
		canyonCtx.fillText(txt, 16, 26 + idx * 20);
	});

	setMetrics(canyonMetrics, [
		["SGD Final Loss (45 steps)", (sgd.losses.at(-1) ?? 0).toFixed(4)],
		["Momentum Final Loss", (mom.losses.at(-1) ?? 0).toFixed(4)],
		["Adam Final Loss", (adam.losses.at(-1) ?? 0).toFixed(4)],
		["Stability Limit 2/κ", (2 / curv).toFixed(3)],
	]);
}

canyonCanvas.addEventListener("pointerdown", (evt) => {
	const pt = getCanvasCoords(canyonCanvas, evt);
	canyonStart = screenToCanyon(pt.x, pt.y);
	renderCanyonLab();
});

canyonLrInput.addEventListener("input", () => {
	canyonLrVal.textContent = Number(canyonLrInput.value).toFixed(2);
	renderCanyonLab();
});

canyonCurvInput.addEventListener("input", () => {
	canyonCurvVal.textContent = canyonCurvInput.value;
	renderCanyonLab();
});

document.querySelectorAll<HTMLButtonElement>("[data-canyon-preset]").forEach((btn) => {
	btn.addEventListener("click", () => {
		const key = btn.dataset.canyonPreset;
		if (key === "gentle") {
			canyonCurvInput.value = "1";
			canyonLrInput.value = "0.12";
		} else if (key === "narrow") {
			canyonCurvInput.value = "14";
			canyonLrInput.value = "0.12";
		} else {
			canyonCurvInput.value = "18";
			canyonLrInput.value = "0.11";
			canyonStart = { x: -3.2, y: 2.1 };
		}
		canyonLrVal.textContent = Number(canyonLrInput.value).toFixed(2);
		canyonCurvVal.textContent = canyonCurvInput.value;
		renderCanyonLab();
	});
});

// ---------------------------------------------------------------------------
// SANDBOX 4: Interactive 2D PCA & Shadow Projection
// ---------------------------------------------------------------------------
const pcaCanvas = getEl<HTMLCanvasElement>("pca-canvas");
const pcaCtx = getCtx(pcaCanvas);
const pcaMetrics = getEl<HTMLElement>("pca-metrics");
const pcaAngleInput = getEl<HTMLInputElement>("pca-angle");
const pcaAngleVal = getEl<HTMLElement>("pca-angle-val");

function defaultCloud(): Vec2[] {
	// Deterministic tilted point cloud
	const pts: Vec2[] = [];
	let seed = 42;
	const rand = () => {
		seed = (seed * 1664525 + 1013904223) % 4294967296;
		return seed / 4294967296 - 0.5;
	};
	for (let i = 0; i < 42; i++) {
		const u = (rand() + rand()) * 3.2;
		const v = (rand() + rand()) * 0.9;
		const cos = Math.cos(0.55);
		const sin = Math.sin(0.55);
		pts.push({ x: u * cos - v * sin, y: u * sin + v * cos });
	}
	return pts;
}

let pcaPoints: Vec2[] = defaultCloud();

function pcaToScreen(p: Vec2): Vec2 {
	const cx = pcaCanvas.width / 2;
	const cy = pcaCanvas.height / 2;
	return { x: cx + p.x * 76, y: cy - p.y * 76 };
}

function screenToPca(px: number, py: number): Vec2 {
	const cx = pcaCanvas.width / 2;
	const cy = pcaCanvas.height / 2;
	return { x: (px - cx) / 76, y: (cy - py) / 76 };
}

function renderPcaLab(): void {
	const c = colors();
	const w = pcaCanvas.width;
	const h = pcaCanvas.height;
	pcaCtx.fillStyle = c.bg;
	pcaCtx.fillRect(0, 0, w, h);

	const summary = computePCA2D(pcaPoints);
	const angleDeg = Number(pcaAngleInput.value);
	const proj = projectPointsOntoAngle(pcaPoints, summary.mean, angleDeg);
	const rad = (angleDeg * Math.PI) / 180;
	const ux = Math.cos(rad);
	const uy = Math.sin(rad);

	// Candidate projection line through mean
	const l1 = pcaToScreen({ x: summary.mean.x - ux * 6, y: summary.mean.y - uy * 6 });
	const l2 = pcaToScreen({ x: summary.mean.x + ux * 6, y: summary.mean.y + uy * 6 });
	pcaCtx.strokeStyle = c.blue;
	pcaCtx.lineWidth = 2.6;
	pcaCtx.beginPath();
	pcaCtx.moveTo(l1.x, l1.y);
	pcaCtx.lineTo(l2.x, l2.y);
	pcaCtx.stroke();

	// Dashed optimal PC1 line for comparison
	const opt1 = pcaToScreen({
		x: summary.mean.x - summary.pc1.x * 6,
		y: summary.mean.y - summary.pc1.y * 6,
	});
	const opt2 = pcaToScreen({
		x: summary.mean.x + summary.pc1.x * 6,
		y: summary.mean.y + summary.pc1.y * 6,
	});
	pcaCtx.save();
	pcaCtx.setLineDash([6, 5]);
	pcaCtx.strokeStyle = c.emerald;
	pcaCtx.lineWidth = 1.6;
	pcaCtx.beginPath();
	pcaCtx.moveTo(opt1.x, opt1.y);
	pcaCtx.lineTo(opt2.x, opt2.y);
	pcaCtx.stroke();
	pcaCtx.restore();

	// Orthogonal red shadow error bars + points
	for (let i = 0; i < pcaPoints.length; i++) {
		const rawPt = pcaPoints[i];
		const projPt = proj.projected[i];
		if (!rawPt || !projPt) continue;
		const orig = pcaToScreen(rawPt);
		const shadow = pcaToScreen(projPt);
		pcaCtx.strokeStyle = c.rose;
		pcaCtx.lineWidth = 1.3;
		pcaCtx.beginPath();
		pcaCtx.moveTo(orig.x, orig.y);
		pcaCtx.lineTo(shadow.x, shadow.y);
		pcaCtx.stroke();

		pcaCtx.fillStyle = c.blue;
		pcaCtx.beginPath();
		pcaCtx.arc(shadow.x, shadow.y, 3.3, 0, Math.PI * 2);
		pcaCtx.fill();

		pcaCtx.fillStyle = c.ink;
		pcaCtx.beginPath();
		pcaCtx.arc(orig.x, orig.y, 4.4, 0, Math.PI * 2);
		pcaCtx.fill();
	}

	const pct = summary.totalVariance > 0 ? (proj.capturedVariance / summary.totalVariance) * 100 : 0;
	const maxPct = summary.totalVariance > 0 ? (summary.lambda1 / summary.totalVariance) * 100 : 0;
	setMetrics(pcaMetrics, [
		["Captured Variance", `${pct.toFixed(1)}% (max ${maxPct.toFixed(1)}%)`],
		["Shadow Error (MSE)", proj.reconstructionMse.toFixed(4)],
		["True Optimal PC1 Angle", `${summary.pc1AngleDeg.toFixed(1)}°`],
		["Points in Cloud", `${pcaPoints.length}`],
	]);
}

pcaAngleInput.addEventListener("input", () => {
	pcaAngleVal.textContent = `${pcaAngleInput.value}°`;
	renderPcaLab();
});

getEl<HTMLButtonElement>("pca-snap").addEventListener("click", () => {
	const summary = computePCA2D(pcaPoints);
	const rounded = Math.round(summary.pc1AngleDeg) % 180;
	pcaAngleInput.value = String(rounded);
	pcaAngleVal.textContent = `${rounded}°`;
	renderPcaLab();
});

getEl<HTMLButtonElement>("pca-outlier").addEventListener("click", () => {
	pcaPoints.push({ x: -2.4, y: 2.3 });
	renderPcaLab();
});

getEl<HTMLButtonElement>("pca-reset").addEventListener("click", () => {
	pcaPoints = defaultCloud();
	renderPcaLab();
});

pcaCanvas.addEventListener("pointerdown", (evt) => {
	const pt = getCanvasCoords(pcaCanvas, evt);
	pcaPoints.push(screenToPca(pt.x, pt.y));
	renderPcaLab();
});

// ---------------------------------------------------------------------------
// Wire Tabs, Hash Routing & Theme Toggle
// ---------------------------------------------------------------------------
const tabButtons = document.querySelectorAll<HTMLButtonElement>(".tab-btn");
const panels = document.querySelectorAll<HTMLElement>(".lab-panel");

function activateTab(tabId: string): void {
	tabButtons.forEach((btn) => {
		btn.classList.toggle("active", btn.dataset.tab === tabId);
	});
	panels.forEach((panel) => {
		panel.classList.toggle("active", panel.id === tabId);
	});
	renderAll();
}

tabButtons.forEach((btn) => {
	btn.addEventListener("click", () => {
		const id = btn.dataset.tab;
		if (id) {
			window.history.replaceState(null, "", `#${id}`);
			activateTab(id);
		}
	});
});

function renderAll(): void {
	renderBasisLab();
	renderPageRankLab();
	renderCanyonLab();
	renderPcaLab();
}

getEl<HTMLButtonElement>("theme-toggle").addEventListener("click", () => {
	rootEl.dataset.theme = isDark() ? "light" : "dark";
	renderAll();
});

const initialHash = window.location.hash.replace("#", "");
if (["basis-lab", "pagerank-lab", "canyon-lab", "pca-lab"].includes(initialHash)) {
	activateTab(initialHash);
} else {
	renderAll();
}
