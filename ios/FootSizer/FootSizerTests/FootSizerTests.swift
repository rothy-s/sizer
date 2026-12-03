import XCTest
import simd
@testable import FootSizer

/// Tiny deterministic LCG so synthetic feet are reproducible across runs (mirrors the
/// Python reference test's `random.Random(seed)`).
private struct LCG {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next01() -> Double {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Double(state >> 11) / Double(1 << 53)
    }
    mutating func uniform(_ lo: Double, _ hi: Double) -> Double { lo + (hi - lo) * next01() }
}

/// Parametric foot with KNOWN dimensions on a noisy floor, rotated by `yawDeg` about vertical.
/// `up` selects the vertical axis (1 = ARKit Y, 2 = CoreMotion Z). Mirrors `make_foot` in
/// `server/tests/foot_geometry_reference.py` so Swift and Python validate the same way.
private func makeFoot(lengthMm: Double, ballWidthMm: Double, instepMm: Double,
                      yawDeg: Double, up: Int, seed: UInt64 = 7) -> [SIMD3<Float>] {
    let outline: [(Double, Double)] = [(0.00, 0.50), (0.12, 0.62), (0.30, 0.55),
                                       (0.50, 0.62), (0.72, 1.00), (0.85, 0.92), (1.00, 0.34)]
    func halfWidthFrac(_ t: Double) -> Double {
        for i in 0..<(outline.count - 1) {
            let (t0, w0) = outline[i], (t1, w1) = outline[i + 1]
            if t >= t0 && t <= t1 {
                let f = (t - t0) / (t1 - t0)
                return (w0 + f * (w1 - w0)) * 0.5
            }
        }
        return 0.18
    }
    let L = lengthMm / 1000.0, Wb = ballWidthMm / 1000.0, Ih = instepMm / 1000.0
    let horiz = [0, 1, 2].filter { $0 != up }
    let a0 = horiz[0], a1 = horiz[1]
    let c = cos(yawDeg * .pi / 180), s = sin(yawDeg * .pi / 180)
    var rng = LCG(seed)
    var pts: [SIMD3<Float>] = []

    func place(_ la: Double, _ wa: Double, _ h: Double) -> SIMD3<Float> {
        var p = SIMD3<Float>(0, 0, 0)
        p[a0] = Float((la * c - wa * s) + rng.uniform(-1.5, 1.5) / 1000.0)
        p[a1] = Float((la * s + wa * c) + rng.uniform(-1.5, 1.5) / 1000.0)
        p[up] = Float(h + rng.uniform(-1.5, 1.5) / 1000.0)
        return p
    }

    for _ in 0..<4000 {
        let t = rng.next01()
        let hw = halfWidthFrac(t) * Wb
        let w = rng.uniform(-hw, hw)
        let la = t * L - L / 2.0
        let dome = pow(sin(.pi * min(1.0, max(0.0, t))), 0.7)
        let top = Ih * dome
        let h = top > 0.005 ? rng.uniform(0, top) : rng.uniform(0, 0.01)
        pts.append(place(la, w, h))
    }
    for _ in 0..<3000 {
        pts.append(place(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.004, 0.010)))
    }
    return pts
}

final class FootMeasurementGeometryTests: XCTestCase {
    func testRecoversKnownDimensionsAcrossSizesAndRotations() {
        let cases: [(Double, Double, Double)] = [
            (280, 100, 68), (250, 95, 60), (300, 110, 72), (235, 88, 55),
        ]
        for (L, W, I) in cases {
            for yaw in [0.0, 20, 45, 75] {
                let pts = makeFoot(lengthMm: L, ballWidthMm: W, instepMm: I, yawDeg: yaw, up: 1)
                guard let m = FootMeasurementGeometry.mondoBallFromXZPoints(pts) else {
                    XCTFail("no foot at L=\(L) yaw=\(yaw)"); continue
                }
                XCTAssertEqual(m.lengthMm, L, accuracy: 14, "length L=\(L) yaw=\(yaw)")
                XCTAssertEqual(m.ballWidthMm, W, accuracy: 7, "width L=\(L) yaw=\(yaw)")
                XCTAssertGreaterThan(m.archHeightMm, 20, "arch should be measured")
            }
        }
    }

    /// The old AABB inflated length badly when a foot sat at an angle; PCA length must be stable.
    func testRotationInvarianceLengthStable() {
        var lengths: [Double] = []
        for yaw in [0.0, 15, 30, 45, 60, 75, 90] {
            let pts = makeFoot(lengthMm: 280, ballWidthMm: 100, instepMm: 68, yawDeg: yaw, up: 1)
            guard let m = FootMeasurementGeometry.mondoBallFromXZPoints(pts) else {
                XCTFail("no foot at yaw=\(yaw)"); continue
            }
            lengths.append(m.lengthMm)
        }
        let spread = (lengths.max() ?? 0) - (lengths.min() ?? 0)
        XCTAssertLessThanOrEqual(spread, 16, "length spread across yaw: \(lengths)")
    }

    func testReferenceHorizontalXYAxis() {
        let pts = makeFoot(lengthMm: 270, ballWidthMm: 100, instepMm: 64, yawDeg: 30, up: 2)
        guard let m = FootMeasurementGeometry.mondoBallFromReferenceHorizontalXY(pts) else {
            XCTFail("expected measurement"); return
        }
        XCTAssertEqual(m.lengthMm, 270, accuracy: 14)
        XCTAssertEqual(m.ballWidthMm, 100, accuracy: 7)
    }

    func testTooFewPointsRejected() {
        let pts: [SIMD3<Float>] = [SIMD3<Float>(0, 0, 0), SIMD3<Float>(0.1, 0.05, 0.1)]
        XCTAssertNil(FootMeasurementGeometry.mondoBallFromXZPoints(pts))
    }

    func testFloorOnlyRejected() {
        var rng = LCG(1)
        var pts: [SIMD3<Float>] = []
        for _ in 0..<3000 {
            pts.append(SIMD3<Float>(Float(rng.uniform(-0.3, 0.3)),
                                    Float(rng.uniform(-0.004, 0.01)),
                                    Float(rng.uniform(-0.3, 0.3))))
        }
        XCTAssertNil(FootMeasurementGeometry.mondoBallFromXZPoints(pts))
    }
}

final class FootSizingLocalTests: XCTestCase {
    func testMondopointRoundsToFiveMillimeters() {
        XCTAssertEqual(FootSizingLocal.mondopoint(lengthMm: 268.0), 270)
        XCTAssertEqual(FootSizingLocal.mondopoint(lengthMm: 262.0), 260)
    }

    func testApproximateUsMensInterpolates() {
        let a = FootSizingLocal.approximateUsMens(lengthMm: 255.0)
        let b = FootSizingLocal.approximateUsMens(lengthMm: 270.0)
        XCTAssertGreaterThan(b, a)
    }
}

final class MeasurementModelsTests: XCTestCase {
    func testMeasurementCreateEncodesSnakeCaseKeys() throws {
        let req = MeasurementCreateRequest(
            gender: "mens",
            deviceId: "unit-test",
            left: FootSideMeasurement(lengthMm: 270, ballWidthMm: 100),
            right: FootSideMeasurement(lengthMm: 268, ballWidthMm: 99)
        )
        let enc = JSONEncoder()
        enc.keyEncodingStrategy = .convertToSnakeCase
        let data = try enc.encode(req)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        XCTAssertEqual(obj["gender"] as? String, "mens")
        XCTAssertEqual(obj["device_id"] as? String, "unit-test")
        let left = obj["left"] as! [String: Any]
        XCTAssertEqual(left["length_mm"] as? Double, 270)
        XCTAssertEqual(left["ball_width_mm"] as? Double, 100)
    }

    func testMeasurementResponseDecodesFromSnakeCaseJSON() throws {
        let json = """
        {"id":"abc","gender":"mens","left_mondo_mm":270,"left_us_approx":10.0,"left_width_code":"standard",
        "right_mondo_mm":270,"right_us_approx":9.8,"right_width_code":"standard"}
        """
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        let r = try dec.decode(MeasurementResponse.self, from: Data(json.utf8))
        XCTAssertEqual(r.id, "abc")
        XCTAssertEqual(r.leftMondoMm, 270)
        XCTAssertEqual(r.leftWidthCode, "standard")
    }
}

/// The on-disk layout is a contract with the Python reader (`server/scanlab/bundle.py`,
/// checked against the same literal bytes in `server/tests/test_scanlab.py`).
final class ScanRecorderTests: XCTestCase {
    private func makeMeta(id: String) -> ScanBundleMeta {
        ScanBundleMeta(
            id: id,
            createdAt: "2026-11-09T00:00:00Z",
            capturePath: "lidar",
            side: "left",
            deviceModel: "iPhone16,1",
            osVersion: "test",
            appVersion: "1.0 (1)",
            algorithm: .current,
            verticalAxis: 1,
            seed: [0.5, -0.25],
            tapCenter: [0.5, 0, -0.25],
            cropRadiusM: 0.22,
            framesFused: 1,
            pointCount: 2,
            frames: [ScanBundleMeta.Frame(
                index: 0, pointCount: 2,
                cameraTransform: ScanRecorder.flatten(matrix_identity_float4x4),
                attitudeQuat: nil
            )],
            outcome: "measured",
            rejectReason: nil,
            measurement: FootSideMeasurement(lengthMm: 270, ballWidthMm: 100, archHeightMm: 60),
            isolatedPointCount: 2,
            hasPhoto: false
        )
    }

    private func makeTempRoot() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("scans-\(UUID().uuidString)")
    }

    func testWritesTightLittleEndianPointsAndSnakeCaseMeta() throws {
        let root = makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        let points: [SIMD3<Float>] = [SIMD3<Float>(1, 2, 3), SIMD3<Float>(-0.5, 0, 0.25)]
        let dir = try ScanRecorder.save(
            meta: makeMeta(id: "scan-test"), points: points,
            frameIndex: [0, ScanRecorder.meshFrameIndex], photoJPEG: nil, in: root
        )

        let pointBytes = [UInt8](try Data(contentsOf: dir.appendingPathComponent("points.f32")))
        XCTAssertEqual(pointBytes, [
            0x00, 0x00, 0x80, 0x3F,  0x00, 0x00, 0x00, 0x40,  0x00, 0x00, 0x40, 0x40,   // 1, 2, 3
            0x00, 0x00, 0x00, 0xBF,  0x00, 0x00, 0x00, 0x00,  0x00, 0x00, 0x80, 0x3E,   // -0.5, 0, 0.25
        ])
        let frameBytes = [UInt8](try Data(contentsOf: dir.appendingPathComponent("frame_index.u8")))
        XCTAssertEqual(frameBytes, [0, 255])
        XCTAssertFalse(FileManager.default.fileExists(atPath: dir.appendingPathComponent("photo.jpg").path))

        let raw = try Data(contentsOf: dir.appendingPathComponent("meta.json"))
        let obj = try JSONSerialization.jsonObject(with: raw) as! [String: Any]
        XCTAssertEqual(obj["schema_version"] as? Int, 1)
        XCTAssertEqual(obj["capture_path"] as? String, "lidar")
        XCTAssertEqual(obj["vertical_axis"] as? Int, 1)
        XCTAssertEqual(obj["point_count"] as? Int, 2)
        XCTAssertEqual(obj["outcome"] as? String, "measured")
        XCTAssertEqual((obj["seed"] as? [Double])?.count, 2)
        XCTAssertNotNil(obj["crop_radius_m"])
        let measurement = obj["measurement"] as! [String: Any]
        XCTAssertEqual(measurement["length_mm"] as? Double, 270)
        XCTAssertEqual(measurement["ball_width_mm"] as? Double, 100)
        let algorithm = obj["algorithm"] as! [String: Any]
        XCTAssertEqual(algorithm["tip_correction_mm"] as? Double, FootMeasurementGeometry.tipCorrectionMm)
        let frames = obj["frames"] as! [[String: Any]]
        XCTAssertEqual((frames[0]["camera_transform"] as? [Double])?.count, 16)

        // And it round-trips through the same snake_case decoding.
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        XCTAssertEqual(try dec.decode(ScanBundleMeta.self, from: raw), makeMeta(id: "scan-test"))
    }

    func testListsOnlyCompleteBundlesAndDeletes() throws {
        let root = makeTempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        XCTAssertTrue(ScanRecorder.bundleDirectories(in: root).isEmpty)

        try ScanRecorder.save(meta: makeMeta(id: "scan-b"), points: [], frameIndex: [], photoJPEG: nil, in: root)
        try ScanRecorder.save(meta: makeMeta(id: "scan-a"), points: [], frameIndex: [], photoJPEG: Data([1, 2]), in: root)
        // A half-written bundle (no meta.json) must be ignored.
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("scan-partial"), withIntermediateDirectories: true
        )

        XCTAssertEqual(ScanRecorder.bundleDirectories(in: root).map(\.lastPathComponent), ["scan-a", "scan-b"])
        ScanRecorder.deleteAll(in: root)
        XCTAssertTrue(ScanRecorder.bundleDirectories(in: root).isEmpty)
    }
}

extension ScanRecorderTests {
    func testColoursAndKeyframesRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("scans-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        var meta = ScanBundleMeta(
            id: "scan-colour", createdAt: "2026-12-03T00:00:00Z", capturePath: "lidar", side: "right",
            deviceModel: "iPhone17,2", osVersion: "test", appVersion: "1.0 (1)", algorithm: .current,
            verticalAxis: 1, seed: nil, tapCenter: [0, 0, 0], cropRadiusM: 0.22, framesFused: 1,
            pointCount: 2, frames: [], outcome: "measured", rejectReason: nil, measurement: nil,
            isolatedPointCount: nil, hasPhoto: false
        )
        meta.hasColors = true
        meta.keyframes = [ScanBundleMeta.Keyframe(
            index: 0, frameIndex: 0,
            cameraTransform: ScanRecorder.flatten(matrix_identity_float4x4),
            intrinsics: [0.75, 1.0, 0.5, 0.5]
        )]
        let points = [SIMD3<Float>(1, 2, 3), SIMD3<Float>(-0.5, 0, 0.25)]
        let dir = try ScanRecorder.save(
            meta: meta, points: points, frameIndex: [0, 0], photoJPEG: nil,
            colors: [255, 0, 10, 20, 30, 40], keyframeJPEGs: [Data([0xFF, 0xD8])], in: root
        )

        XCTAssertEqual([UInt8](try Data(contentsOf: dir.appendingPathComponent("colors.u8"))), [255, 0, 10, 20, 30, 40])
        XCTAssertTrue(FileManager.default.fileExists(atPath: dir.appendingPathComponent("keyframe_00.jpg").path))
        let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json"))) as! [String: Any]
        XCTAssertEqual(obj["has_colors"] as? Bool, true)
        let keyframes = obj["keyframes"] as! [[String: Any]]
        XCTAssertEqual(keyframes[0]["frame_index"] as? Int, 0)
        XCTAssertEqual((keyframes[0]["intrinsics"] as? [Double])?.count, 4)

        let scan = try ScanRecorder.load(dir)
        XCTAssertEqual(scan.points, points)
        XCTAssertEqual(scan.frameIndex, [0, 0])
        XCTAssertEqual(scan.colors, [255, 0, 10, 20, 30, 40])
        XCTAssertEqual(scan.meta, meta)
        XCTAssertEqual(ScanRecorder.latestMeasuredBundle(side: "right", in: root)?.lastPathComponent, "scan-colour")
        XCTAssertNil(ScanRecorder.latestMeasuredBundle(side: "left", in: root))
    }

    func testColourBytesThatDoNotMatchThePointsAreIgnored() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("scans-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        var meta = ScanBundleMeta(
            id: "scan-short", createdAt: "2026-12-03T00:00:00Z", capturePath: "lidar", side: nil,
            deviceModel: "x", osVersion: "x", appVersion: "x", algorithm: .current, verticalAxis: 1,
            seed: nil, tapCenter: nil, cropRadiusM: 0.22, framesFused: 1, pointCount: 2, frames: [],
            outcome: "rejected", rejectReason: nil, measurement: nil, isolatedPointCount: nil, hasPhoto: false
        )
        meta.hasColors = true
        let dir = try ScanRecorder.save(
            meta: meta, points: [.zero, .one], frameIndex: [0, 0], photoJPEG: nil, colors: [1, 2, 3], in: root
        )
        XCTAssertTrue(try ScanRecorder.load(dir).colors.isEmpty)
    }
}

final class DepthColourTests: XCTestCase {
    func testYCbCrToRGB() {
        // Neutral chroma is grey at the luma value, in both ranges.
        XCTAssertTrue(FootDepthSampling.rgbFromYCbCr(y: 128, cb: 128, cr: 128, videoRange: false) == (128, 128, 128))
        XCTAssertTrue(FootDepthSampling.rgbFromYCbCr(y: 235, cb: 128, cr: 128, videoRange: true) == (255, 255, 255))
        XCTAssertTrue(FootDepthSampling.rgbFromYCbCr(y: 16, cb: 128, cr: 128, videoRange: true) == (0, 0, 0))
        // BT.601 full-range primaries.
        let red = FootDepthSampling.rgbFromYCbCr(y: 76, cb: 85, cr: 255, videoRange: false)
        XCTAssertGreaterThan(red.0, 250); XCTAssertLessThan(red.1, 6); XCTAssertLessThan(red.2, 6)
        let blue = FootDepthSampling.rgbFromYCbCr(y: 29, cb: 255, cr: 107, videoRange: false)
        XCTAssertLessThan(blue.0, 6); XCTAssertLessThan(blue.1, 6); XCTAssertGreaterThan(blue.2, 250)
    }
}

/// A synthetic sweep: a floor with a 60 mm-radius dome on it, seen by cameras on a ring.
final class SweepPacingTests: XCTestCase {
    func testAFrameIsTakenOnlyAfterMovingOrTurning() {
        var pose = matrix_identity_float4x4
        XCTAssertTrue(FootScanARViewController.hasMoved(from: nil, to: pose, minMoveM: 0.03, minTurnDeg: 5))
        let start = pose
        pose.columns.3.x = 0.01
        XCTAssertFalse(FootScanARViewController.hasMoved(from: start, to: pose, minMoveM: 0.03, minTurnDeg: 5))
        pose.columns.3.x = 0.04
        XCTAssertTrue(FootScanARViewController.hasMoved(from: start, to: pose, minMoveM: 0.03, minTurnDeg: 5))
        let turned = simd_float4x4(simd_quatf(angle: 8 * .pi / 180, axis: SIMD3<Float>(0, 1, 0)))
        XCTAssertTrue(FootScanARViewController.hasMoved(from: start, to: turned, minMoveM: 0.03, minTurnDeg: 5))
    }

    func testFramesTooCloseOrTooFarAreRefused() {
        XCTAssertNotNil(FootScanARViewController.rangeAdvice(distanceM: 0.19))
        XCTAssertNil(FootScanARViewController.rangeAdvice(distanceM: 0.4))
        XCTAssertNotNil(FootScanARViewController.rangeAdvice(distanceM: 1.0))
    }

    func testLivePreviewLeavesTheFloorOut() {
        var points: [SIMD3<Float>] = []
        for i in 0..<4000 {
            let x = Float(i % 80) * 0.005, z = Float(i / 80) * 0.005
            points.append(SIMD3<Float>(x, -0.4 + Float(i % 3) * 0.001, z))
        }
        for i in 0..<500 { points.append(SIMD3<Float>(0.1, -0.4 + 0.02 + Float(i % 50) * 0.001, 0.1)) }
        let shown = FootScanARViewController.pointsAboveFloor(points, limit: 12_000)
        XCTAssertEqual(shown.count, 500)
        XCTAssertTrue(shown.allSatisfy { $0.y > -0.39 })
    }

    func testGoingRoundTheFootVisitsAllEightSectors() {
        var seen = Set<Int>()
        for step in 0..<16 {
            let a = (Float(step) + 0.5) / 16 * 2 * .pi
            seen.insert(FootScanARViewController.sector(dx: cos(a), dz: sin(a)))
        }
        XCTAssertEqual(seen, Set(0..<8))
    }
}

final class ScanReconstructionTests: XCTestCase {
    static let domeRadius: Float = 0.06
    static let red = SIMD3<UInt8>(220, 40, 30)
    static let green = SIMD3<UInt8>(30, 200, 60)

    struct Sweep {
        var input: ScanReconstruction.Input
        var cameras: [SIMD3<Float>]
    }

    /// `offsets[f]` shifts every sample of frame `f` (a stand-in for pose drift).
    static func makeSweep(frames: Int = 8, offsets: [SIMD3<Float>] = []) -> Sweep {
        var input = ScanReconstruction.Input(points: [])
        var cameras: [SIMD3<Float>] = []
        for f in 0..<frames {
            let angle = Float(f) / Float(frames) * 2 * .pi
            let cam = SIMD3<Float>(0.3 * cos(angle), 0.35, 0.3 * sin(angle))
            cameras.append(cam)
            input.cameraPositions[f] = cam
            let shift = f < offsets.count ? offsets[f] : .zero
            // Stagger the grid per frame so frames do not sample identical spots.
            let jitter = Float(f) * 0.0004
            var x: Float = -0.15 + jitter
            while x <= 0.15 {
                var z: Float = -0.15 + jitter
                while z <= 0.15 {
                    let r2 = x * x + z * z
                    let onDome = r2 < domeRadius * domeRadius
                    let p = SIMD3<Float>(x, onDome ? (domeRadius * domeRadius - r2).squareRoot() : 0, z)
                    // Keep what this camera can see (the dome hides the floor behind it).
                    let n = onDome ? simd_normalize(p) : SIMD3<Float>(0, 1, 0)
                    if simd_dot(n, simd_normalize(cam - p)) > 0.15 {
                        input.points.append(p + shift)
                        input.frameIndex.append(UInt8(f))
                        let c = onDome ? red : green
                        input.colors.append(contentsOf: [c.x, c.y, c.z])
                    }
                    z += 0.003
                }
                x += 0.003
            }
        }
        input.center = .zero
        return Sweep(input: input, cameras: cameras)
    }

    func testFootMeshIsAClosedPlainSolidWithoutTheFloor() throws {
        let sweep = Self.makeSweep()
        let input = sweep.input
        let options = ScanReconstruction.Options()
        let volume = try XCTUnwrap(ScanReconstruction.fuseVolume(
            points: input.points, colors: [], frameIndex: input.frameIndex,
            cameraPositions: input.cameraPositions, options: options
        ))
        let foot = input.points.filter { $0.y > 0.005 }
        let mesh = ScanReconstruction.footMesh(
            volume, minFrames: 2, footPoints: foot, allPoints: input.points, options: options
        )
        XCTAssertGreaterThan(mesh.triangles.count / 3, 500)
        XCTAssertTrue(mesh.colors.isEmpty)
        XCTAssertEqual(mesh.plainTriangles, mesh.triangles)

        // Watertight: every edge belongs to exactly two triangles.
        var edges: [UInt64: Int] = [:]
        var t = 0
        while t + 2 < mesh.triangles.count {
            for o in 0..<3 {
                let a = UInt64(mesh.triangles[t + o]), b = UInt64(mesh.triangles[t + (o + 1) % 3])
                edges[min(a, b) << 32 | max(a, b), default: 0] += 1
            }
            t += 3
        }
        XCTAssertTrue(edges.values.allSatisfy { $0 == 2 })

        var top: Float = 0
        for p in mesh.positions {
            XCTAssertGreaterThan(p.y, 0.001, "the floor is cut away")
            XCTAssertLessThan((p.x * p.x + p.z * p.z).squareRoot(), Self.domeRadius + options.footMarginM + 0.006)
            top = max(top, p.y)
        }
        XCTAssertEqual(top, Self.domeRadius, accuracy: 0.008)
    }

    func testFootMeshIsEmptyWithoutALockedOnFoot() throws {
        let input = Self.makeSweep().input
        let options = ScanReconstruction.Options()
        let volume = try XCTUnwrap(ScanReconstruction.fuseVolume(
            points: input.points, colors: [], frameIndex: input.frameIndex,
            cameraPositions: input.cameraPositions, options: options
        ))
        let mesh = ScanReconstruction.footMesh(volume, minFrames: 2, footPoints: [], allPoints: input.points, options: options)
        XCTAssertTrue(mesh.triangles.isEmpty)
    }

    func testMeshFollowsTheSurfaceAndFacesOutwards() {
        let sweep = Self.makeSweep()
        let model = ScanReconstruction.build(sweep.input)
        let mesh = model.mesh
        XCTAssertGreaterThan(mesh.triangles.count / 3, 2000)
        XCTAssertEqual(mesh.normals.count, mesh.positions.count)
        XCTAssertEqual(mesh.colors.count, mesh.positions.count)

        var worst: Float = 0
        var outward = 0
        var redOnDome = 0, domeVertices = 0
        for (i, p) in mesh.positions.enumerated() {
            let horizontal = (p.x * p.x + p.z * p.z).squareRoot()
            // Skip the crease where dome meets floor: a fused surface rounds it off.
            if abs(horizontal - Self.domeRadius) < 0.012 { continue }
            let onDome = horizontal < Self.domeRadius
            let distance = onDome ? abs(simd_length(p) - Self.domeRadius) : abs(p.y)
            worst = max(worst, distance)
            let expected = onDome ? simd_normalize(p) : SIMD3<Float>(0, 1, 0)
            if simd_dot(mesh.normals[i], expected) > 0.7 { outward += 1 }
            if onDome, horizontal < Self.domeRadius - 0.02 {
                domeVertices += 1
                if mesh.colors[i].x > 0.6, mesh.colors[i].y < 0.4 { redOnDome += 1 }
            }
        }
        XCTAssertLessThan(worst, 0.004, "mesh strays from the true surface")
        XCTAssertGreaterThan(Float(outward), 0.95 * Float(mesh.positions.count) * 0.8)
        XCTAssertGreaterThan(domeVertices, 100)
        XCTAssertGreaterThan(Float(redOnDome), 0.95 * Float(domeVertices))
    }

    func testCloudKeepsColourAndSitsOnTheFloor() {
        let model = ScanReconstruction.build(Self.makeSweep().input)
        XCTAssertTrue(model.hasColor)
        XCTAssertGreaterThan(model.cloud.points.count, 5000)
        XCTAssertEqual(model.cloud.colors.count, model.cloud.points.count)
        let lowest = model.cloud.points.map(\.y).min() ?? 1
        XCTAssertEqual(lowest, 0, accuracy: 0.002)
        XCTAssertEqual(model.radius, 0.21, accuracy: 0.03)
    }

    func testRegistrationPullsDriftedFramesBackTogether() {
        // Every other frame is recorded 8 mm too high and 6 mm sideways.
        let offsets = (0..<8).map { $0 % 2 == 1 ? SIMD3<Float>(0.006, 0.008, 0) : SIMD3<Float>(repeating: 0) }
        let sweep = Self.makeSweep(offsets: offsets)
        var points = sweep.input.points
        var cams = sweep.input.cameraPositions
        let corrections = ScanReconstruction.registerFrames(
            points: &points, frameIndex: sweep.input.frameIndex, cameraPositions: &cams, options: .init()
        )
        XCTAssertFalse(corrections.isEmpty)

        func floorSpread(_ pts: [SIMD3<Float>]) -> Float {
            let ys = pts.filter { ($0.x * $0.x + $0.z * $0.z).squareRoot() > 0.09 }.map(\.y)
            let mean = ys.reduce(0, +) / Float(ys.count)
            return (ys.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Float(ys.count)).squareRoot()
        }
        let before = floorSpread(sweep.input.points)
        let after = floorSpread(points)
        XCTAssertGreaterThan(before, 0.0035)
        XCTAssertLessThan(after, before * 0.4)
    }

    func testEachTriangleIsPaintedFromACameraThatSeesIt() {
        let sweep = Self.makeSweep()
        var input = sweep.input
        // Two photos from opposite sides, both looking at the dome.
        for cam in [SIMD3<Float>(0.3, 0.3, 0), SIMD3<Float>(-0.3, 0.3, 0)] {
            let z = simd_normalize(cam - SIMD3<Float>(0, 0.02, 0))        // camera looks along −z
            let x = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), z))
            let y = simd_cross(z, x)
            input.keyframes.append(ScanReconstruction.Keyframe(
                cameraTransform: simd_float4x4(SIMD4<Float>(x, 0), SIMD4<Float>(y, 0), SIMD4<Float>(z, 0), SIMD4<Float>(cam, 1)),
                intrinsics: SIMD4<Float>(0.75, 1.0, 0.5, 0.5)
            ))
        }
        var options = ScanReconstruction.Options()
        options.registerFrames = false
        let model = ScanReconstruction.build(input, options: options)
        XCTAssertEqual(model.mesh.patches.count, 2)
        XCTAssertGreaterThan(model.mesh.texturedShare, 0.6)

        for patch in model.mesh.patches {
            let kf = model.keyframes[patch.keyframe]
            let camPos = SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z)
            let w2c = kf.cameraTransform.inverse
            for (i, p) in patch.positions.enumerated() {
                XCTAssertGreaterThan(simd_dot(patch.normals[i], simd_normalize(camPos - p)), 0.29)
                let uv = patch.uvs[i]
                XCTAssertTrue(uv.x >= 0 && uv.x <= 1 && uv.y >= 0 && uv.y <= 1)
                let again = ScanReconstruction.project(p, worldToCamera: w2c, intrinsics: kf.intrinsics)!
                XCTAssertEqual(again.uv.x, uv.x, accuracy: 1e-4)
                XCTAssertEqual(again.uv.y, uv.y, accuracy: 1e-4)
            }
            // The dome's far side belongs to the other photo: each patch stays on its own half.
            let dome = patch.positions.filter { $0.y > 0.02 }
            let meanX = dome.map(\.x).reduce(0, +) / Float(max(1, dome.count))
            XCTAssertGreaterThan(meanX * camPos.x, 0)
        }
    }

    func testProjectionPutsTheOpticalAxisAtThePrincipalPoint() {
        // Camera at the origin looking along −z; +x is right in the photo, +y is up.
        let k = SIMD4<Float>(0.75, 1.0, 0.5, 0.5)
        let centre = ScanReconstruction.project(SIMD3<Float>(0, 0, -1), worldToCamera: matrix_identity_float4x4, intrinsics: k)!
        XCTAssertEqual(centre.uv.x, 0.5, accuracy: 1e-6)
        XCTAssertEqual(centre.uv.y, 0.5, accuracy: 1e-6)
        XCTAssertEqual(centre.depth, 1, accuracy: 1e-6)
        let upRight = ScanReconstruction.project(SIMD3<Float>(0.2, 0.1, -1), worldToCamera: matrix_identity_float4x4, intrinsics: k)!
        XCTAssertEqual(upRight.uv.x, 0.65, accuracy: 1e-5)
        XCTAssertEqual(upRight.uv.y, 0.4, accuracy: 1e-5)      // up in the world is towards the top (v = 0)
        XCTAssertNil(ScanReconstruction.project(SIMD3<Float>(0, 0, 1), worldToCamera: matrix_identity_float4x4, intrinsics: k))
    }

    func testTooFewPointsGiveAnEmptyModel() {
        let model = ScanReconstruction.build(ScanReconstruction.Input(points: [.zero, .one]))
        XCTAssertTrue(model.cloud.points.isEmpty)
        XCTAssertTrue(model.mesh.triangles.isEmpty)
    }
}
