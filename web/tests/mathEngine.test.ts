import { describe, expect, it } from "vitest";
import {
	analyzeBasis2D,
	buildMicroWeb,
	computePCA2D,
	dot2,
	mat2MulVec,
	pageRankStep,
	projectPointsOntoAngle,
	runCanyonOptimizer,
} from "../src/mathEngine.ts";

describe("Math-for-ML Web Lab Engine", () => {
	it("produces orthonormal Gram-Schmidt frame and valid reflection involution", () => {
		const res = analyzeBasis2D({ x: 1, y: 1.5 }, { x: -1, y: 2 });
		expect(res.isSingular).toBe(false);
		expect(Math.abs(dot2(res.e1, res.e2))).toBeLessThan(1e-10);

		const v = { x: 2.3, y: -1.1 };
		const once = mat2MulVec(res.reflection, v);
		const twice = mat2MulVec(res.reflection, once);
		expect(twice.x).toBeCloseTo(v.x, 10);
		expect(twice.y).toBeCloseTo(v.y, 10);

		// Mirror axis itself stays invariant under reflection
		const onMirror = mat2MulVec(res.reflection, res.e1);
		expect(onMirror.x).toBeCloseTo(res.e1.x, 10);
		expect(onMirror.y).toBeCloseTo(res.e1.y, 10);
	});

	it("converges PageRank to CatBabel #1 and escapes Geoff's spider trap with damping", () => {
		const web6 = buildMicroWeb(false);
		let r = new Array<number>(web6.names.length).fill(1 / web6.names.length);
		for (let i = 0; i < 120; i++) {
			r = pageRankStep(web6, r, 1.0).next;
		}
		const sum6 = r.reduce((a, b) => a + b, 0);
		expect(sum6).toBeCloseTo(1.0, 10);
		const bestIdx = r.indexOf(Math.max(...r));
		expect(web6.names[bestIdx]).toBe("CatBabel");

		// With spider trap + d=0.85, Geoff does NOT absorb 100% of surfers
		const web7 = buildMicroWeb(true);
		let r7 = new Array<number>(web7.names.length).fill(1 / web7.names.length);
		for (let i = 0; i < 120; i++) {
			r7 = pageRankStep(web7, r7, 0.85).next;
		}
		expect(r7[6]).toBeLessThan(0.45);
		expect(r7[2]).toBeGreaterThan(0.15);
	});

	it("shows Adam and Momentum converging strongly inside a narrow canyon", () => {
		const start = { x: -3.2, y: 1.8 };
		const adam = runCanyonOptimizer(start, "adam", 0.08, 12, 80);
		const mom = runCanyonOptimizer(start, "momentum", 0.06, 12, 80);
		expect(adam.losses.at(-1) ?? 99).toBeLessThan(0.05);
		expect(mom.losses.at(-1) ?? 99).toBeLessThan(0.05);
	});

	it("maximizes captured variance and minimizes MSE at the true PC1 angle", () => {
		const pts = [
			{ x: -2.0, y: -1.1 },
			{ x: -1.0, y: -0.4 },
			{ x: 0.0, y: 0.1 },
			{ x: 1.0, y: 0.5 },
			{ x: 2.0, y: 0.9 },
		];
		const summary = computePCA2D(pts);
		const atPc1 = projectPointsOntoAngle(pts, summary.mean, summary.pc1AngleDeg);
		const atOrtho = projectPointsOntoAngle(pts, summary.mean, (summary.pc1AngleDeg + 90) % 180);

		expect(atPc1.capturedVariance).toBeCloseTo(summary.lambda1, 8);
		expect(atPc1.reconstructionMse).toBeCloseTo(summary.lambda2, 8);
		expect(atPc1.capturedVariance + atPc1.reconstructionMse).toBeCloseTo(summary.totalVariance, 8);
		expect(atPc1.reconstructionMse).toBeLessThan(atOrtho.reconstructionMse);
	});
});
