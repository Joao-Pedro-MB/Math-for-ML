/**
 * Pure, typed 2D/graph/optimization math kernels powering the Math-for-ML Web Lab.
 * Mirrors the exact invariants tested in the Python `math_for_ml` package.
 */

export interface Vec2 {
	readonly x: number;
	readonly y: number;
}

export interface Mat2 {
	readonly a: number;
	readonly b: number;
	readonly c: number;
	readonly d: number;
}

export interface BasisAnalysis {
	readonly e1: Vec2;
	readonly e2: Vec2;
	readonly determinant: number;
	readonly conditionNumber: number;
	readonly reflection: Mat2;
	readonly isSingular: boolean;
}

export function norm2(v: Vec2): number {
	return Math.hypot(v.x, v.y);
}

export function dot2(u: Vec2, v: Vec2): number {
	return u.x * v.x + u.y * v.y;
}

export function mat2MulVec(m: Mat2, v: Vec2): Vec2 {
	return {
		x: m.a * v.x + m.b * v.y,
		y: m.c * v.x + m.d * v.y,
	};
}

/**
 * Orthonormalize [b1, b2] via Modified Gram-Schmidt and construct T = E diag(1, -1) E^T.
 */
export function analyzeBasis2D(b1: Vec2, b2: Vec2): BasisAnalysis {
	const det = b1.x * b2.y - b1.y * b2.x;
	const n1 = norm2(b1);
	if (n1 < 1e-9) {
		return {
			e1: { x: 1, y: 0 },
			e2: { x: 0, y: 1 },
			determinant: 0,
			conditionNumber: Number.POSITIVE_INFINITY,
			reflection: { a: 1, b: 0, c: 0, d: -1 },
			isSingular: true,
		};
	}

	const e1: Vec2 = { x: b1.x / n1, y: b1.y / n1 };
	const proj = dot2(b2, e1);
	const u2: Vec2 = { x: b2.x - proj * e1.x, y: b2.y - proj * e1.y };
	const n2 = norm2(u2);
	const isSingular = n2 < 1e-6;
	const e2: Vec2 = isSingular ? { x: -e1.y, y: e1.x } : { x: u2.x / n2, y: u2.y / n2 };

	// Exact 2x2 singular values via eigenvalues of B^T B
	const g11 = dot2(b1, b1);
	const g22 = dot2(b2, b2);
	const g12 = dot2(b1, b2);
	const tr = g11 + g22;
	const disc = Math.sqrt(Math.max(0, (g11 - g22) ** 2 + 4 * g12 * g12));
	const sMax = Math.sqrt(Math.max(0, 0.5 * (tr + disc)));
	const sMin = Math.sqrt(Math.max(0, 0.5 * (tr - disc)));
	const conditionNumber = sMin < 1e-9 ? Number.POSITIVE_INFINITY : sMax / sMin;

	// T = E * diag(1, -1) * E^T = e1 e1^T - e2 e2^T
	const reflection: Mat2 = {
		a: e1.x * e1.x - e2.x * e2.x,
		b: e1.x * e1.y - e2.x * e2.y,
		c: e1.y * e1.x - e2.y * e2.x,
		d: e1.y * e1.y - e2.y * e2.y,
	};

	return {
		e1,
		e2,
		determinant: det,
		conditionNumber,
		reflection,
		isSingular,
	};
}

export interface MicroWeb {
	readonly names: readonly string[];
	readonly columns: readonly (readonly number[])[];
}

export function buildMicroWeb(includeSpiderTrap: boolean): MicroWeb {
	if (!includeSpiderTrap) {
		return {
			names: ["Avocado", "Bullseye", "CatBabel", "Dromeda", "eTings", "FaceSpace"],
			// columns[j] lists outgoing target indices from page j
			columns: [[1, 2, 3], [0, 2], [0, 3, 5], [2], [1, 3], [2, 4]],
		};
	}
	return {
		names: ["Avocado", "Bullseye", "CatBabel", "Dromeda", "eTings", "FaceSpace", "Geoff (Trap)"],
		columns: [[1, 2, 3], [0, 2], [0, 3, 5], [2], [1, 3], [2, 3, 6], [6]],
	};
}

export function pageRankStep(
	web: MicroWeb,
	ranks: readonly number[],
	damping: number,
): { next: number[]; l1Diff: number } {
	const n = web.names.length;
	const next = new Array<number>(n).fill((1 - damping) / n);
	let danglingMass = 0;

	for (let src = 0; src < n; src++) {
		const targets = web.columns[src] ?? [];
		const rSrc = ranks[src] ?? 0;
		if (targets.length === 0) {
			danglingMass += rSrc;
		} else {
			const share = (damping * rSrc) / targets.length;
			for (const dst of targets) {
				next[dst] = (next[dst] ?? 0) + share;
			}
		}
	}

	if (danglingMass > 0) {
		const add = (damping * danglingMass) / n;
		for (let i = 0; i < n; i++) {
			next[i] = (next[i] ?? 0) + add;
		}
	}

	const total = next.reduce((acc, v) => acc + v, 0);
	let l1Diff = 0;
	for (let i = 0; i < n; i++) {
		next[i] = (next[i] ?? 0) / total;
		l1Diff += Math.abs((next[i] ?? 0) - (ranks[i] ?? 0));
	}
	return { next, l1Diff };
}

export interface OptimizerResult {
	readonly path: readonly Vec2[];
	readonly losses: readonly number[];
}

/**
 * Anisotropic quadratic canyon loss L(x, y) = 0.5 * (x^2 + curvature * y^2).
 */
export function canyonLossAndGrad(p: Vec2, curvature: number): { loss: number; grad: Vec2 } {
	const loss = 0.5 * (p.x * p.x + curvature * p.y * p.y);
	return {
		loss,
		grad: { x: p.x, y: curvature * p.y },
	};
}

export function runCanyonOptimizer(
	start: Vec2,
	mode: "sgd" | "momentum" | "adam",
	lr: number,
	curvature: number,
	steps: number,
): OptimizerResult {
	let x = start.x;
	let y = start.y;
	let vx = 0;
	let vy = 0;
	let mx = 0;
	let my = 0;
	let sx = 0;
	let sy = 0;

	const path: Vec2[] = [{ x, y }];
	const losses: number[] = [canyonLossAndGrad({ x, y }, curvature).loss];

	for (let t = 1; t <= steps; t++) {
		const { grad } = canyonLossAndGrad({ x, y }, curvature);
		if (mode === "sgd") {
			x -= lr * grad.x;
			y -= lr * grad.y;
		} else if (mode === "momentum") {
			vx = 0.85 * vx + grad.x;
			vy = 0.85 * vy + grad.y;
			x -= lr * vx;
			y -= lr * vy;
		} else {
			const b1 = 0.9;
			const b2 = 0.999;
			mx = b1 * mx + (1 - b1) * grad.x;
			my = b1 * my + (1 - b1) * grad.y;
			sx = b2 * sx + (1 - b2) * grad.x * grad.x;
			sy = b2 * sy + (1 - b2) * grad.y * grad.y;
			const mxHat = mx / (1 - b1 ** t);
			const myHat = my / (1 - b1 ** t);
			const sxHat = sx / (1 - b2 ** t);
			const syHat = sy / (1 - b2 ** t);
			// Adam scales naturally to step units, so apply 3.5x relative to small SGD lr
			const adamLr = Math.min(0.45, lr * 4.5);
			x -= (adamLr * mxHat) / (Math.sqrt(sxHat) + 1e-8);
			y -= (adamLr * myHat) / (Math.sqrt(syHat) + 1e-8);
		}

		// Clamp wildly diverging SGD paths so canvas remains readable
		x = Math.max(-8, Math.min(8, x));
		y = Math.max(-8, Math.min(8, y));
		path.push({ x, y });
		losses.push(canyonLossAndGrad({ x, y }, curvature).loss);
	}

	return { path, losses };
}

export interface PCA2DSummary {
	readonly mean: Vec2;
	readonly pc1: Vec2;
	readonly pc2: Vec2;
	readonly lambda1: number;
	readonly lambda2: number;
	readonly totalVariance: number;
	readonly pc1AngleDeg: number;
}

export function computePCA2D(points: readonly Vec2[]): PCA2DSummary {
	const n = points.length;
	if (n === 0) {
		return {
			mean: { x: 0, y: 0 },
			pc1: { x: 1, y: 0 },
			pc2: { x: 0, y: 1 },
			lambda1: 0,
			lambda2: 0,
			totalVariance: 0,
			pc1AngleDeg: 0,
		};
	}

	let mx = 0;
	let my = 0;
	for (const p of points) {
		mx += p.x;
		my += p.y;
	}
	mx /= n;
	my /= n;

	let sxx = 0;
	let syy = 0;
	let sxy = 0;
	for (const p of points) {
		const dx = p.x - mx;
		const dy = p.y - my;
		sxx += dx * dx;
		syy += dy * dy;
		sxy += dx * dy;
	}
	sxx /= n;
	syy /= n;
	sxy /= n;

	const tr = sxx + syy;
	const disc = Math.sqrt(Math.max(0, (sxx - syy) ** 2 + 4 * sxy * sxy));
	const lambda1 = 0.5 * (tr + disc);
	const lambda2 = Math.max(0, 0.5 * (tr - disc));

	let vx = lambda1 - syy;
	let vy = sxy;
	if (Math.hypot(vx, vy) < 1e-12) {
		vx = 1;
		vy = 0;
	}
	const vn = Math.hypot(vx, vy);
	let pc1: Vec2 = { x: vx / vn, y: vy / vn };
	if (pc1.x < 0) {
		pc1 = { x: -pc1.x, y: -pc1.y };
	}
	const pc2: Vec2 = { x: -pc1.y, y: pc1.x };
	const angleRad = Math.atan2(pc1.y, pc1.x);
	const pc1AngleDeg = ((angleRad * 180) / Math.PI + 180) % 180;

	return {
		mean: { x: mx, y: my },
		pc1,
		pc2,
		lambda1,
		lambda2,
		totalVariance: lambda1 + lambda2,
		pc1AngleDeg,
	};
}

export function projectPointsOntoAngle(
	points: readonly Vec2[],
	mean: Vec2,
	angleDeg: number,
): {
	projected: Vec2[];
	capturedVariance: number;
	reconstructionMse: number;
} {
	const rad = (angleDeg * Math.PI) / 180;
	const ux = Math.cos(rad);
	const uy = Math.sin(rad);
	const projected: Vec2[] = [];
	let capSum = 0;
	let errSum = 0;

	for (const p of points) {
		const dx = p.x - mean.x;
		const dy = p.y - mean.y;
		const coord = dx * ux + dy * uy;
		const px = mean.x + coord * ux;
		const py = mean.y + coord * uy;
		projected.push({ x: px, y: py });
		capSum += coord * coord;
		const rx = p.x - px;
		const ry = p.y - py;
		errSum += rx * rx + ry * ry;
	}

	const n = Math.max(1, points.length);
	return {
		projected,
		capturedVariance: capSum / n,
		reconstructionMse: errSum / n,
	};
}
