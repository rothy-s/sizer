import ARKit
import RealityKit
import SwiftUI
import UIKit
import simd

/// LiDAR capture: tap on a foot, then **Capture**. We accumulate **dense scene-depth samples**
/// (plus nearby mesh vertices) in a sphere around the tap — much higher resolution than
/// `ARMeshAnchor` alone — then derive **foot length** and **ball width** (mm) from a horizontal AABB.
final class FootScanARViewController: UIViewController, ARSessionDelegate {
    var onCaptured: ((FootSideMeasurement) -> Void)?
    var onError: ((String) -> Void)?
    /// "left" / "right" — only used to label the recorded scan bundle.
    var side: String?
    /// Called on the main thread after a scan bundle has been written to disk.
    var onScanRecorded: (() -> Void)?

    private var arView: ARView!
    private var statusLabel: UILabel!
    private var trackingWarningLabel: UILabel!
    private var captureButton: UIButton!
    private var coverageRing: SweepCoverageRing!
    private var lastLivePointsTime: TimeInterval = 0
    private var debugTextView: UITextView!

    private var lastDebugTextUpdate: TimeInterval = 0
    private var lastMeshSyncTime: TimeInterval = 0
    private var sessionInterrupted = false
    private var lastSessionError: String?
    private var lastMeshBuildError: String?
    private var lastDepthSampleCount: Int = 0

    /// RealityKit entities for scene mesh (bright blue); keyed by `ARMeshAnchor.identifier`.
    private var meshAnchorEntities = [UUID: AnchorEntity]()

    /// Sweep capture: depth frames are fused in ARKit world space while the user moves the
    /// phone around the foot, so the heel (hidden behind the leg from above) gets seen.
    private var sweepActive = false
    private var sweepFinishRequested = false
    private var sweepStartTime: TimeInterval = 0
    private var lastSweepSampleTime: TimeInterval = 0
    /// The sweep runs until the user taps Finish; this is only a backstop for a phone left
    /// scanning. There is no countdown, so going all the way round is not a race.
    private let sweepDuration: TimeInterval = 120
    private let sweepSampleInterval: TimeInterval = 0.2
    /// A frame is fused only once the phone has moved or turned this much since the last
    /// one, so holding still (or going slowly) does not use up the scan's budget.
    private let sweepMinMoveM: Float = 0.03
    private let sweepMinTurnDeg: Float = 5
    private var lastSweepCameraTransform: simd_float4x4?
    /// LiDAR depth is unreliable closer than this (the floor lands at a different height
    /// from frame to frame, and slabs of it end up in the foot), so nearer frames are skipped.
    static let minScanDistanceM: Float = 0.25
    static let maxScanDistanceM: Float = 0.8
    /// Which of 8 compass sectors around the foot the phone has scanned from (bit per sector).
    private var sweepSectors: UInt8 = 0
    /// `frame_index.u8` is one byte and 255 marks mesh vertices.
    private let maxSweepFrames = 150
    private var scanCenter: SIMD3<Float> = .zero
    private var scanAccumPoints: [SIMD3<Float>] = []
    /// Parallel to `scanAccumPoints`: which fused frame each point came from (recorded bundles).
    private var scanAccumFrame: [UInt8] = []
    private var scanFrames: [ScanBundleMeta.Frame] = []
    /// Parallel to `scanAccumPoints`: sRGB r,g,b per point, for the 3D views.
    private var scanAccumColors: [UInt8] = []
    /// False once any fused frame had no readable camera image.
    private var scanColorsValid = true
    /// Photos kept for texturing the 3D mesh: one each time the view of the foot has turned
    /// by `keyframeMinAngleDeg`.
    private var scanKeyframes: [ScanBundleMeta.Keyframe] = []
    private var scanKeyframeJPEGs: [Data] = []
    private var scanKeyframeDirections: [SIMD3<Float>] = []
    private let maxKeyframes = 12
    private let keyframeMinAngleDeg: Float = 25
    private let scanRadiusMeters: Float = 0.22
    /// Raw samples across the whole sweep (fused down by consensus before measuring).
    private let maxScanPoints = 900_000
    private var footPointCloudAnchor: AnchorEntity?
    private static let startTitle = "Start scan"

    /// Unlit so the mesh stays visible in AR (lit `SimpleMaterial` can look black with no scene lights).
    private static func sceneMeshMaterial() -> RealityKit.Material {
        var mat = UnlitMaterial()
        mat.color = .init(
            tint: UIColor(red: 0.12, green: 0.55, blue: 1.0, alpha: 0.55),
            texture: nil
        )
        if #available(iOS 18.0, *) {
            mat.faceCulling = .none
        }
        return mat
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black

        let supportsMesh = ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh)
            || ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification)
        guard supportsMesh else {
            onError?("This device does not support LiDAR scene mesh. Use a Pro model iPhone/iPad or enter measurements manually.")
            return
        }

        arView = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        arView.translatesAutoresizingMaskIntoConstraints = false
        arView.session.delegate = self
        view.addSubview(arView)
        NSLayoutConstraint.activate([
            arView.topAnchor.constraint(equalTo: view.topAnchor),
            arView.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            arView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            arView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
        ])

        let config = ARWorldTrackingConfiguration()
        // ARKit does not expose a “finer mesh” LOD; reconstruction detail is OS-defined.
        // Prefer classified mesh when available (same underlying density, adds face labels).
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
            config.sceneReconstruction = .meshWithClassification
        } else {
            config.sceneReconstruction = .mesh
        }
        // The measurement is built from LiDAR depth frames; without these semantics
        // `frame.sceneDepth` is nil and only the coarse scene mesh (~300 vertices) is left.
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        }
        // Skip HDR environment maps — reduces GPU work; not needed for foot mesh capture.
        config.environmentTexturing = .none
        // RealityKit scene graph updates must run on the main queue; default delegate queue is background.
        arView.session.delegateQueue = DispatchQueue.main
        arView.session.run(config)
        // Always show Apple’s scene mesh wireframe as fallback; custom blue mesh draws on top when it succeeds.
        arView.debugOptions.insert(.showSceneUnderstanding)

        statusLabel = UILabel()
        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        statusLabel.textColor = .white
        statusLabel.numberOfLines = 0
        statusLabel.font = .preferredFont(forTextStyle: .footnote)
        statusLabel.text = "Roll up your trouser leg. Point at the foot, tap it, then Start scan and move the phone slowly around the foot, low and round to the heel."
        view.addSubview(statusLabel)

        trackingWarningLabel = UILabel()
        trackingWarningLabel.translatesAutoresizingMaskIntoConstraints = false
        trackingWarningLabel.numberOfLines = 0
        trackingWarningLabel.font = .preferredFont(forTextStyle: .caption1)
        trackingWarningLabel.textColor = .white
        trackingWarningLabel.backgroundColor = UIColor.systemOrange.withAlphaComponent(0.92)
        trackingWarningLabel.layer.cornerRadius = 8
        trackingWarningLabel.layer.masksToBounds = true
        trackingWarningLabel.isHidden = true
        trackingWarningLabel.textAlignment = .center
        view.addSubview(trackingWarningLabel)

        NSLayoutConstraint.activate([
            statusLabel.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 16),
            statusLabel.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -16),
            statusLabel.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 16),
            trackingWarningLabel.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 12),
            trackingWarningLabel.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -12),
            trackingWarningLabel.topAnchor.constraint(equalTo: statusLabel.bottomAnchor, constant: 10),
        ])

        coverageRing = SweepCoverageRing()
        coverageRing.translatesAutoresizingMaskIntoConstraints = false
        coverageRing.isHidden = true
        view.addSubview(coverageRing)
        NSLayoutConstraint.activate([
            coverageRing.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            coverageRing.topAnchor.constraint(equalTo: trackingWarningLabel.bottomAnchor, constant: 10),
            coverageRing.widthAnchor.constraint(equalToConstant: 96),
            coverageRing.heightAnchor.constraint(equalToConstant: 96),
        ])

        captureButton = UIButton(type: .system)
        captureButton.setTitle(Self.startTitle, for: .normal)
        captureButton.titleLabel?.font = .boldSystemFont(ofSize: 17)
        captureButton.backgroundColor = UIColor.systemBlue
        captureButton.setTitleColor(.white, for: .normal)
        captureButton.layer.cornerRadius = 12
        captureButton.translatesAutoresizingMaskIntoConstraints = false
        captureButton.addTarget(self, action: #selector(captureTapped), for: .touchUpInside)
        view.addSubview(captureButton)
        NSLayoutConstraint.activate([
            captureButton.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            captureButton.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -20),
            captureButton.widthAnchor.constraint(equalToConstant: 240),
            captureButton.heightAnchor.constraint(equalToConstant: 48),
        ])

        debugTextView = UITextView()
        debugTextView.translatesAutoresizingMaskIntoConstraints = false
        debugTextView.isEditable = false
        debugTextView.isScrollEnabled = true
        debugTextView.backgroundColor = UIColor.black.withAlphaComponent(0.62)
        debugTextView.textColor = .white
        debugTextView.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        debugTextView.textContainerInset = UIEdgeInsets(top: 8, left: 8, bottom: 8, right: 8)
        debugTextView.text = "Debug: starting session…"
        view.addSubview(debugTextView)
        NSLayoutConstraint.activate([
            debugTextView.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 8),
            debugTextView.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -8),
            debugTextView.bottomAnchor.constraint(equalTo: captureButton.topAnchor, constant: -12),
            debugTextView.heightAnchor.constraint(equalToConstant: 150),
        ])

        let tap = UITapGestureRecognizer(target: self, action: #selector(screenTapped(_:)))
        arView.addGestureRecognizer(tap)
    }

    private func appendDebugLine(_ line: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.debugTextView.text = (self.debugTextView.text ?? "") + "\n" + line
            let len = (self.debugTextView.text as NSString).length
            if len > 0 {
                let bottom = NSRange(location: len - 1, length: 1)
                self.debugTextView.scrollRangeToVisible(bottom)
            }
        }
    }

    private var lastTapScreenPoint: CGPoint?

    @objc private func screenTapped(_ gr: UITapGestureRecognizer) {
        lastTapScreenPoint = gr.location(in: arView)
        statusLabel.textColor = .white
        if !sweepActive { statusLabel.text = "Tap Start scan, then move the phone slowly around the foot." }
    }

    @objc private func captureTapped() {
        if sweepActive {
            sweepFinishRequested = true
            return
        }

        guard let point = lastTapScreenPoint else {
            statusLabel.text = "Tap on the foot in the AR view first."
            return
        }

        // Prefer the scene mesh (cheap, already in world space). The mesh is often missing —
        // ARKit has not built it yet, or the foot is too close to mesh — so fall back to a
        // depth-backed ARKit raycast through the same screen point.
        var hitPoint: SIMD3<Float>?
        if let ray = arView.ray(through: point) {
            hitPoint = closestMeshPoint(toRayOrigin: ray.origin, direction: simd_normalize(ray.direction))
        }
        if hitPoint == nil {
            hitPoint = depthRaycastPoint(at: point)
        }
        guard let hit = hitPoint else {
            showProblem("Couldn't find a surface there. Move the phone slowly over the foot and floor for a second, then tap the foot and Capture again.")
            return
        }

        scanCenter = hit
        resetScanAccumulation()
        sweepActive = true
        sweepFinishRequested = false
        sweepStartTime = 0
        lastSweepSampleTime = 0
        lastSweepCameraTransform = nil
        sweepSectors = 0
        lastLivePointsTime = 0
        coverageRing.setPaused(false)
        coverageRing.update(seen: 0, current: nil)
        coverageRing.isHidden = false
        lastDepthSampleCount = 0
        removeFootPointCloud()
        captureButton.setTitle("Finish scan", for: .normal)
        arView.debugOptions.remove(.showSceneUnderstanding)
        for e in meshAnchorEntities.values {
            e.isEnabled = false
        }
        statusLabel.textColor = .white
        statusLabel.text = "Hold the phone about 40 cm from the foot and move slowly around it — low and round to the heel. Take your time, then tap Finish scan."
    }

    /// World point under a screen point from ARKit's raycast (LiDAR depth backed), nearest first.
    private func depthRaycastPoint(at point: CGPoint) -> SIMD3<Float>? {
        guard let query = arView.makeRaycastQuery(from: point, allowing: .estimatedPlane, alignment: .any),
              let first = arView.session.raycast(query).first else { return nil }
        let t = first.worldTransform.columns.3
        return SIMD3<Float>(t.x, t.y, t.z)
    }

    /// Recoverable problem: say it inside the scanner so the user can retry straight away.
    /// (An alert on the parent screen only appears after the scanner is closed.)
    private func showProblem(_ message: String) {
        statusLabel.textColor = .systemYellow
        statusLabel.text = message
    }

    /// True once the camera has travelled or turned enough since `last` to add a new view.
    static func hasMoved(from last: simd_float4x4?, to now: simd_float4x4, minMoveM: Float, minTurnDeg: Float) -> Bool {
        guard let last else { return true }
        let a = last.columns.3, b = now.columns.3
        if simd_distance(SIMD3<Float>(a.x, a.y, a.z), SIMD3<Float>(b.x, b.y, b.z)) >= minMoveM { return true }
        let fa = last.columns.2, fb = now.columns.2
        let cosTurn = simd_dot(SIMD3<Float>(fa.x, fa.y, fa.z), SIMD3<Float>(fb.x, fb.y, fb.z))
        return cosTurn <= cos(minTurnDeg * .pi / 180)
    }

    /// What to tell the user when the phone is outside LiDAR's working range, else `nil`.
    static func rangeAdvice(distanceM: Float) -> String? {
        if distanceM < minScanDistanceM {
            return "Too close — pull the phone back to about 40 cm from the foot. Scanning is paused."
        }
        if distanceM > maxScanDistanceM {
            return "Too far — bring the phone to about 40 cm from the foot. Scanning is paused."
        }
        return nil
    }

    /// A thinned set of the samples that stand above the floor (ARKit world Y is up), for
    /// the live preview: the foot and ankle, not the floor around them.
    static func pointsAboveFloor(_ points: [SIMD3<Float>], limit: Int) -> [SIMD3<Float>] {
        guard !points.isEmpty else { return [] }
        let bin: Float = 0.004
        var histogram: [Int: Int] = [:]
        for i in Swift.stride(from: 0, to: points.count, by: max(1, points.count / 20_000)) {
            histogram[Int((points[i].y / bin).rounded(.down)), default: 0] += 1
        }
        // The floor is the most-sampled height in the lower part of the scan.
        let lowest = histogram.keys.min() ?? 0
        let floorBin = histogram.filter { $0.key <= lowest + 15 }.max { $0.value < $1.value }?.key ?? lowest
        let floorY = (Float(floorBin) + 0.5) * bin
        var out: [SIMD3<Float>] = []
        out.reserveCapacity(limit)
        var kept = 0
        for p in points where p.y > floorY + 0.014 && p.y < floorY + 0.14 { kept += 1 }
        let step = max(1, kept / max(1, limit))
        var n = 0
        for p in points where p.y > floorY + 0.014 && p.y < floorY + 0.14 {
            if n % step == 0 { out.append(p) }
            n += 1
        }
        return out
    }

    /// Compass sector (0..<8) of a camera standing `dx`,`dz` from the foot.
    static func sector(dx: Float, dz: Float) -> Int {
        var angle = atan2(dz, dx)
        if angle < 0 { angle += 2 * .pi }
        return min(7, Int(angle / (.pi / 4)))
    }

    /// Appends one frame's raw samples (no de-duplication: fusion happens at the end, and
    /// the raw frames are what gets recorded). Returns how many were added.
    @discardableResult
    private func appendScanPoints(_ samples: FootDepthSampling.Samples, frameIndex: UInt8) -> Int {
        let room = max(0, maxScanPoints - scanAccumPoints.count)
        let take = samples.points.prefix(room)
        scanAccumPoints.append(contentsOf: take)
        scanAccumFrame.append(contentsOf: repeatElement(frameIndex, count: take.count))
        scanAccumColors.append(contentsOf: samples.colors.prefix(take.count * 3))
        if !samples.hasColor, !take.isEmpty { scanColorsValid = false }
        return take.count
    }

    /// Keeps this frame's photo when it shows the foot from a direction not covered yet.
    private func addKeyframeIfNovel(frame: ARFrame, frameIndex: Int) {
        guard scanKeyframes.count < maxKeyframes else { return }
        let t = frame.camera.transform.columns.3
        let offset = SIMD3<Float>(t.x, t.y, t.z) - scanCenter
        guard simd_length(offset) > 0.01 else { return }
        let direction = simd_normalize(offset)
        let minCos = cos(keyframeMinAngleDeg * .pi / 180)
        if scanKeyframeDirections.contains(where: { simd_dot($0, direction) > minCos }) { return }
        guard let jpeg = ScanRecorder.jpegData(from: frame.capturedImage, orientation: .up) else { return }
        let k = frame.camera.intrinsics
        let size = frame.camera.imageResolution
        let w = Float(size.width), h = Float(size.height)
        guard w > 0, h > 0 else { return }
        scanKeyframes.append(ScanBundleMeta.Keyframe(
            index: scanKeyframes.count,
            frameIndex: frameIndex,
            cameraTransform: ScanRecorder.flatten(frame.camera.transform),
            intrinsics: [k.columns.0.x / w, k.columns.1.y / h, k.columns.2.x / w, k.columns.2.y / h]
        ))
        scanKeyframeJPEGs.append(jpeg)
        scanKeyframeDirections.append(direction)
    }

    private func resetScanAccumulation() {
        scanAccumPoints.removeAll(keepingCapacity: false)
        scanAccumFrame.removeAll(keepingCapacity: false)
        scanFrames.removeAll(keepingCapacity: false)
        scanAccumColors.removeAll(keepingCapacity: false)
        scanColorsValid = true
        scanKeyframes.removeAll(keepingCapacity: false)
        scanKeyframeJPEGs.removeAll(keepingCapacity: false)
        scanKeyframeDirections.removeAll(keepingCapacity: false)
    }

    /// Saves the fused cloud exactly as the engine saw it (accepted or rejected) so the
    /// capture can be replayed offline, then clears the accumulation buffers.
    private func recordScanAndReset(
        frame: ARFrame,
        seed: SIMD2<Float>?,
        result: FootMeasurementGeometry.Result?,
        rejectReason: String?
    ) {
        // ARKit's camera image is landscape; the app is portrait-only.
        let photo = ScanRecorder.jpegData(from: frame.capturedImage, orientation: .right)
        var meta = ScanBundleMeta(
            id: ScanRecorder.newScanID(),
            createdAt: ScanRecorder.timestamp(),
            capturePath: "lidar",
            side: side,
            deviceModel: ScanRecorder.deviceModel(),
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            appVersion: ScanRecorder.appVersion(),
            algorithm: .current,
            verticalAxis: 1,
            seed: seed.map { [$0.x, $0.y] },
            tapCenter: [scanCenter.x, scanCenter.y, scanCenter.z],
            cropRadiusM: scanRadiusMeters,
            framesFused: scanFrames.count,
            pointCount: scanAccumPoints.count,
            frames: scanFrames,
            outcome: result == nil ? "rejected" : "measured",
            rejectReason: rejectReason,
            measurement: result?.measurement,
            isolatedPointCount: result?.isolatedPoints.count,
            hasPhoto: photo != nil
        )
        meta.heelHidden = result?.heelHidden
        // Schema 2: points.f32 holds the raw per-frame samples; the engine input is their fusion.
        meta.schemaVersion = 2
        let colors = scanColorsValid && scanAccumColors.count == scanAccumPoints.count * 3 ? scanAccumColors : []
        meta.hasColors = colors.isEmpty ? nil : true
        meta.keyframes = scanKeyframes.isEmpty ? nil : scanKeyframes
        ScanRecorder.saveInBackground(
            meta: meta,
            points: scanAccumPoints,
            frameIndex: scanAccumFrame,
            photoJPEG: photo,
            colors: colors,
            keyframeJPEGs: scanKeyframeJPEGs,
            completion: onScanRecorded
        )
        resetScanAccumulation()
    }

    private func restoreDebugMeshes() {
        arView.debugOptions.insert(.showSceneUnderstanding)
        for e in meshAnchorEntities.values {
            e.isEnabled = true
        }
    }

    private func removeFootPointCloud() {
        if let a = footPointCloudAnchor {
            arView.scene.removeAnchor(a)
            footPointCloudAnchor = nil
        }
    }

    private func showFootPointCloud(points: [SIMD3<Float>], cameraTransform: simd_float4x4) {
        removeFootPointCloud()
        do {
            let mesh = try FootDepthSampling.meshResource(
                from: points,
                cameraTransform: cameraTransform,
                quadHalfMeters: 0.0025
            )
            let model = ModelEntity(mesh: mesh, materials: [FootDepthSampling.pointCloudMaterial()])
            let anchor = AnchorEntity(world: .zero)
            anchor.addChild(model)
            arView.scene.addAnchor(anchor)
            footPointCloudAnchor = anchor
        } catch {
            // Visualization is optional; sizing still uses the same point set.
        }
    }

    private func finishFootScan(frame: ARFrame) {
        sweepActive = false
        coverageRing.isHidden = true
        removeFootPointCloud()
        sweepFinishRequested = false
        captureButton.setTitle(Self.startTitle, for: .normal)

        // Only depth samples are measured. The scene mesh is too coarse (and lags a moving
        // leg), so its vertices are no longer mixed in.
        // Consensus fusion: keep only surfaces that several frames agree on.
        let fused = FootMeasurementGeometry.fuseFrames(points: scanAccumPoints, frameIndex: scanAccumFrame)
        lastDepthSampleCount = fused.count

        let seed = SIMD2<Float>(scanCenter.x, scanCenter.z)

        // The coarse scene mesh alone cannot describe a foot — never measure from it.
        let depthPointCount = scanFrames.reduce(0) { $0 + $1.pointCount }
        guard depthPointCount > 0 else {
            recordScanAndReset(frame: frame, seed: seed, result: nil, rejectReason: "no_depth")
            restoreDebugMeshes()
            showProblem("No LiDAR depth reached the scanner. Hold the phone 30–50 cm above the foot and try again.")
            return
        }

        guard fused.count >= 80 else {
            recordScanAndReset(frame: frame, seed: seed, result: nil, rejectReason: "too_few_points")
            restoreDebugMeshes()
            showProblem("Not enough fused points (\(lastDepthSampleCount)). Move closer, improve light, and try again.")
            return
        }

        // Isolate + measure the foot the user tapped (seed = tap in world X/Z). The engine
        // strips the floor, drops the leg, and keeps the connected foot cluster.
        guard let result = FootMeasurementGeometry.measure(
            points: fused, verticalAxis: 1, seed: seed
        ) else {
            removeFootPointCloud()
            recordScanAndReset(frame: frame, seed: seed, result: nil, rejectReason: "no_lock_on")
            restoreDebugMeshes()
            showProblem("Couldn't lock onto a single foot (\(lastDepthSampleCount) pts). Put the foot flat on the floor, tap right on it, sweep slowly, and try again.")
            return
        }

        // Show ONLY the locked-on foot cluster (green) — visual confirmation of the lock.
        showFootPointCloud(points: result.isolatedPoints, cameraTransform: frame.camera.transform)
        let m = result.measurement
        // A foot's ball is roughly 35–42% of its length. Much wider means floor or a
        // neighbouring object was swept into the lock-on, so the numbers are not a foot's.
        if m.ballWidthMm > 0.5 * m.lengthMm || m.lengthMm > 360 {
            removeFootPointCloud()
            recordScanAndReset(frame: frame, seed: seed, result: result, rejectReason: "implausible_shape")
            restoreDebugMeshes()
            showProblem(String(
                format: "That picked up more than the foot (%.0f × %.0f mm). Scan again from about 40 cm away, with nothing else near the foot.",
                m.lengthMm, m.ballWidthMm
            ))
            return
        }
        if result.heelHidden {
            // The length would be a guess (and short). Keep the scanner open for another sweep
            // rather than hand a wrong length to the results.
            recordScanAndReset(frame: frame, seed: seed, result: result, rejectReason: "heel_not_seen")
            restoreDebugMeshes()
            showProblem(String(
                format: "Heel not seen (width %.0f mm looks fine). Scan again and bring the phone low and right round behind the heel.",
                m.ballWidthMm
            ))
            return
        }
        recordScanAndReset(frame: frame, seed: seed, result: result, rejectReason: nil)
        statusLabel.textColor = .white
        statusLabel.text = String(
            format: "Locked on ✓  %.0f × %.0f mm · arch %.0f mm (%d pts)",
            m.lengthMm, m.ballWidthMm, m.archHeightMm, result.isolatedPoints.count
        )
        onCaptured?(m)
    }

    /// Custom blue mesh visualization (drawn in addition to `.showSceneUnderstanding` wireframe).
    private func upsertBlueMeshEntity(for meshAnchor: ARMeshAnchor) {
        do {
            let meshResource = try Self.meshResource(from: meshAnchor.geometry)
            let mat = Self.sceneMeshMaterial()
            lastMeshBuildError = nil
            if let existing = meshAnchorEntities[meshAnchor.identifier],
               let modelEntity = existing.children.first as? ModelEntity {
                modelEntity.model = ModelComponent(mesh: meshResource, materials: [mat])
            } else {
                let modelEntity = ModelEntity(mesh: meshResource, materials: [mat])
                let anchorEntity = AnchorEntity(anchor: meshAnchor)
                anchorEntity.addChild(modelEntity)
                arView.scene.addAnchor(anchorEntity)
                meshAnchorEntities[meshAnchor.identifier] = anchorEntity
            }
        } catch {
            lastMeshBuildError = String(describing: error)
        }
    }

    /// Builds a `MeshResource` from ARKit geometry (no `MeshResource.generate(from: ARMeshGeometry)` on all SDKs).
    private static func meshResource(from geometry: ARMeshGeometry) throws -> MeshResource {
        do {
            return try meshResource(from: geometry, includeNormals: true)
        } catch {
            return try meshResource(from: geometry, includeNormals: false)
        }
    }

    private static func meshResource(from geometry: ARMeshGeometry, includeNormals: Bool) throws -> MeshResource {
        let positions = readSIMD3Array(from: geometry.vertices)
        let indices = readTriangleIndices(from: geometry.faces)
        guard !positions.isEmpty, !indices.isEmpty, indices.count % 3 == 0 else {
            throw MeshBuildError.invalidBuffers
        }
        var descriptor = MeshDescriptor(name: "sceneMesh")
        descriptor.positions = MeshBuffers.Positions(positions)
        descriptor.primitives = .triangles(indices)
        if includeNormals {
            let normalsSource = geometry.normals
            if normalsSource.count > 0, normalsSource.count == positions.count {
                descriptor.normals = MeshBuffers.Normals(readSIMD3Array(from: normalsSource))
            }
        }
        return try MeshResource.generate(from: [descriptor])
    }

    private enum MeshBuildError: Error {
        case invalidBuffers
    }

    private static func readSIMD3Array(from source: ARGeometrySource) -> [SIMD3<Float>] {
        let count = source.count
        let stride = source.stride
        let offset = source.offset
        let base = source.buffer.contents()
        var out: [SIMD3<Float>] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            let byteOffset = offset + stride * i
            let v = base.advanced(by: byteOffset).assumingMemoryBound(to: SIMD3<Float>.self).pointee
            out.append(v)
        }
        return out
    }

    /// `ARGeometryElement.count` is the number of **primitives** (triangles), not raw index count.
    /// Prefer the subscript API (no `offset` / manual index buffer walk — `offset` was removed from this type).
    private static func readTriangleIndices(from faces: ARGeometryElement) -> [UInt32] {
        let primitiveCount = faces.count
        let indicesPerPrimitive = faces.indexCountPerPrimitive
        var indices: [UInt32] = []
        indices.reserveCapacity(primitiveCount * indicesPerPrimitive)
        for p in 0..<primitiveCount {
            // Subscript returns integer indices; may be UInt16 when `bytesPerIndex == 2`.
            for idx in faces[p] {
                indices.append(UInt32(idx))
            }
        }
        return indices
    }

    private func removeMeshEntity(for meshAnchor: ARMeshAnchor) {
        if let entity = meshAnchorEntities.removeValue(forKey: meshAnchor.identifier) {
            arView.scene.removeAnchor(entity)
        }
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        for anchor in anchors {
            guard let meshAnchor = anchor as? ARMeshAnchor else { continue }
            upsertBlueMeshEntity(for: meshAnchor)
        }
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        for anchor in anchors {
            guard let meshAnchor = anchor as? ARMeshAnchor else { continue }
            upsertBlueMeshEntity(for: meshAnchor)
        }
    }

    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        for anchor in anchors {
            guard let meshAnchor = anchor as? ARMeshAnchor else { continue }
            removeMeshEntity(for: meshAnchor)
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let now = frame.timestamp

        // Mesh anchors don’t always arrive via `didAdd` before we care; re-sync from the frame periodically.
        if now - lastMeshSyncTime >= 0.2 {
            lastMeshSyncTime = now
            for anchor in frame.anchors {
                if let meshAnchor = anchor as? ARMeshAnchor {
                    upsertBlueMeshEntity(for: meshAnchor)
                }
            }
        }

        if sweepActive {
            if sweepStartTime == 0 { sweepStartTime = now }
            let elapsed = now - sweepStartTime
            let trackingOK: Bool
            if case .normal = frame.camera.trackingState { trackingOK = true } else { trackingOK = false }

            // Fuse only well-tracked frames: a frame placed with a bad pose smears the cloud.
            let camT = frame.camera.transform.columns.3
            let range = Self.rangeAdvice(distanceM: simd_distance(SIMD3<Float>(camT.x, camT.y, camT.z), scanCenter))
            if let advice = range {
                statusLabel.textColor = .systemYellow
                statusLabel.text = advice
            } else if statusLabel.textColor == .systemYellow {
                statusLabel.textColor = .white
                statusLabel.text = "Good distance. Keep going round slowly, low behind the heel."
            }
            coverageRing.setPaused(range != nil)

            if trackingOK, range == nil, now - lastSweepSampleTime >= sweepSampleInterval, scanFrames.count < maxSweepFrames,
               Self.hasMoved(from: lastSweepCameraTransform, to: frame.camera.transform,
                             minMoveM: sweepMinMoveM, minTurnDeg: sweepMinTurnDeg) {
                lastSweepSampleTime = now
                lastSweepCameraTransform = frame.camera.transform
                let depthPts = FootDepthSampling.worldSamplesNear(
                    frame: frame,
                    centerWorld: scanCenter,
                    radiusMeters: scanRadiusMeters,
                    pixelStride: 2,
                    maxPoints: 8000,
                    preferSmoothed: false,
                    minConfidence: 2
                )
                let frameIndex = scanFrames.count
                let added = appendScanPoints(depthPts, frameIndex: UInt8(frameIndex))
                if added > 0 { addKeyframeIfNovel(frame: frame, frameIndex: frameIndex) }
                scanFrames.append(ScanBundleMeta.Frame(
                    index: frameIndex,
                    pointCount: added,
                    cameraTransform: ScanRecorder.flatten(frame.camera.transform),
                    attitudeQuat: nil
                ))
                if added > 0 {
                    let t = frame.camera.transform.columns.3
                    sweepSectors |= 1 << UInt8(Self.sector(dx: t.x - scanCenter.x, dz: t.z - scanCenter.z))
                }
                let seen = sweepSectors.nonzeroBitCount
                let used = max(
                    Double(scanFrames.count) / Double(maxSweepFrames),
                    Double(scanAccumPoints.count) / Double(maxScanPoints)
                )
                let room = used > 0.8 ? " Nearly full — finish soon." : ""
                statusLabel.text = seen >= 8
                    ? "All 8 sides seen ✓ Tap Finish scan.\(room)"
                    : "\(seen) of 8 sides seen. Keep going round slowly, low behind the heel. Tap Finish scan when done.\(room)"
            }

            // Live feedback: where the phone is on the ring, and the surface captured so far
            // painted green in place, so gaps are visible while there is still time to fill them.
            let camPos = frame.camera.transform.columns.3
            coverageRing.update(
                seen: sweepSectors,
                current: Self.sector(dx: camPos.x - scanCenter.x, dz: camPos.z - scanCenter.z)
            )
            if now - lastLivePointsTime >= 1, !scanAccumPoints.isEmpty {
                lastLivePointsTime = now
                showFootPointCloud(
                    points: Self.pointsAboveFloor(scanAccumPoints, limit: 12_000),
                    cameraTransform: frame.camera.transform
                )
            }

            if sweepFinishRequested || elapsed >= sweepDuration
                || scanFrames.count >= maxSweepFrames || scanAccumPoints.count >= maxScanPoints {
                finishFootScan(frame: frame)
            }
        }

        if now - lastDebugTextUpdate < 0.25 { return }
        lastDebugTextUpdate = now

        if !arView.debugOptions.contains(.showSceneUnderstanding) {
            arView.debugOptions.insert(.showSceneUnderstanding)
        }

        updateTrackingBanner(state: frame.camera.trackingState)

        let meshAnchors = frame.anchors.compactMap { $0 as? ARMeshAnchor }.count
        let tracking = describeTracking(frame.camera.trackingState)
        let light = frame.lightEstimate.map { est in
            String(format: "%.0f lx", est.ambientIntensity)
        } ?? "n/a"

        let lines = """
        t=\(String(format: "%.2f", now)) tracking=\(tracking)
        anchors mesh=\(meshAnchors) total=\(frame.anchors.count)
        blue mesh entities=\(meshAnchorEntities.count)
        depth fuse: sweeping=\(sweepActive) frames=\(scanFrames.count) accumPts=\(scanAccumPoints.count) lastFused=\(lastDepthSampleCount)
        mesh build err: \(lastMeshBuildError ?? "none")
        light=\(light) interrupted=\(sessionInterrupted)
        session err: \(lastSessionError ?? "none")
        slam_note: internal VIO may log "poor slam" — often harmless; see orange banner if tracking dips.
        """
        DispatchQueue.main.async { [weak self] in
            self?.debugTextView.text = lines
        }
    }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        updateTrackingBanner(state: camera.trackingState)
    }

    func sessionWasInterrupted(_ session: ARSession) {
        sessionInterrupted = true
        appendDebugLine("sessionWasInterrupted")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        sessionInterrupted = false
        appendDebugLine("sessionInterruptionEnded — resuming (no reset; reset clears mesh)")
        if let config = session.configuration {
            session.run(config, options: [])
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        lastSessionError = error.localizedDescription
        appendDebugLine("didFailWithError: \(error.localizedDescription)")
    }

    private func updateTrackingBanner(state: ARCamera.TrackingState) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            switch state {
            case .normal:
                self.trackingWarningLabel.isHidden = true
            case .notAvailable:
                self.trackingWarningLabel.isHidden = false
                self.trackingWarningLabel.text = "AR tracking unavailable. Add light and aim at textured surfaces."
            case .limited(let reason):
                self.trackingWarningLabel.isHidden = false
                self.trackingWarningLabel.text = self.trackingTip(for: reason)
            @unknown default:
                self.trackingWarningLabel.isHidden = true
            }
        }
    }

    private func trackingTip(for reason: ARCamera.TrackingState.Reason) -> String {
        switch reason {
        case .excessiveMotion:
            return "Tracking limited (motion): move slowly — fast motion hurts SLAM and mesh updates."
        case .insufficientFeatures:
            return "Tracking limited (visual features): show carpet, grout lines, or clutter — plain floors are hard for AR."
        case .initializing:
            return "AR still initializing — pan the room slowly until this clears."
        case .relocalizing:
            return "Relocalizing map — revisit the same area or walk slowly to recover tracking."
        @unknown default:
            return "Tracking limited — improve lighting and move slowly."
        }
    }

    private func describeTracking(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal:
            return "normal"
        case .notAvailable:
            return "notAvailable"
        case .limited(let reason):
            switch reason {
            case .excessiveMotion: return "limited(excessiveMotion)"
            case .insufficientFeatures: return "limited(insufficientFeatures)"
            case .initializing: return "limited(initializing)"
            case .relocalizing: return "limited(relocalizing)"
            @unknown default: return "limited(unknown)"
            }
        @unknown default:
            return "unknown"
        }
    }

    /// Nearest scene-mesh vertex to the camera ray (within a tube), used as the foot region center.
    private func closestMeshPoint(toRayOrigin origin: SIMD3<Float>, direction: SIMD3<Float>) -> SIMD3<Float>? {
        let dir = simd_normalize(direction)
        var bestPerp: Float = 0.18
        var best: SIMD3<Float>?
        for anchor in arView.session.currentFrame?.anchors ?? [] {
            guard let meshAnchor = anchor as? ARMeshAnchor else { continue }
            let verts = meshVertexWorldPositions(anchor: meshAnchor)
            // Use every vertex (no subsampling) so ray–mesh matching uses full ARKit detail.
            for v in verts {
                let t = simd_dot(v - origin, dir)
                guard t > 0.08, t < 4.0 else { continue }
                let proj = origin + dir * t
                let perp = simd_distance(v, proj)
                if perp < bestPerp {
                    bestPerp = perp
                    best = v
                }
            }
        }
        return best
    }

    private func meshVertexWorldPositions(anchor: ARMeshAnchor) -> [SIMD3<Float>] {
        let geometry = anchor.geometry
        let src = geometry.vertices
        let count = src.count
        let stride = src.stride
        let offset = src.offset
        let buffer = src.buffer.contents()
        let transform = anchor.transform
        var out: [SIMD3<Float>] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            let byteOffset = offset + stride * i
            let ptr = buffer.advanced(by: byteOffset).assumingMemoryBound(to: SIMD3<Float>.self)
            let local = ptr.pointee
            let world = transform * SIMD4<Float>(local.x, local.y, local.z, 1)
            out.append(SIMD3<Float>(world.x, world.y, world.z))
        }
        return out
    }
}

struct ARFootScannerSheet: UIViewControllerRepresentable {
    var side: String? = nil
    var onCaptured: (FootSideMeasurement) -> Void
    var onError: (String) -> Void
    var onDismiss: () -> Void
    var onScanRecorded: () -> Void = {}

    func makeUIViewController(context: Context) -> FootScanARViewController {
        let c = FootScanARViewController()
        c.side = side
        c.onScanRecorded = onScanRecorded
        c.onCaptured = { m in
            onCaptured(m)
            // Brief delay so the dense green point cloud is visible before the sheet dismisses.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.65) {
                onDismiss()
            }
        }
        c.onError = { msg in
            onError(msg)
        }
        return c
    }

    func updateUIViewController(_ uiViewController: FootScanARViewController, context: Context) {}
}


/// A ring of 8 segments, one per direction around the foot: green once scanned from there.
/// It is drawn as a map with the user at the bottom, so the gaps show which way to walk.
final class SweepCoverageRing: UIView {
    private var seen: UInt8 = 0
    private var current: Int?
    private let countLabel = UILabel()

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .clear
        isOpaque = false
        isUserInteractionEnabled = false
        countLabel.textColor = .white
        countLabel.font = .monospacedDigitSystemFont(ofSize: 20, weight: .semibold)
        countLabel.textAlignment = .center
        addSubview(countLabel)
        isAccessibilityElement = true
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    /// Dims the ring while frames are being skipped (phone too close or too far).
    func setPaused(_ paused: Bool) {
        let target: CGFloat = paused ? 0.35 : 1
        if alpha != target { alpha = target }
    }

    func update(seen: UInt8, current: Int?) {
        guard seen != self.seen || current != self.current else { return }
        self.seen = seen
        self.current = current
        countLabel.text = "\(seen.nonzeroBitCount)/8"
        accessibilityLabel = "\(seen.nonzeroBitCount) of 8 sides scanned"
        setNeedsDisplay()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        countLabel.frame = bounds
    }

    override func draw(_ rect: CGRect) {
        let center = CGPoint(x: bounds.midX, y: bounds.midY)
        let width: CGFloat = 10
        let radius = min(bounds.width, bounds.height) / 2 - width / 2 - 4
        let backdrop = UIBezierPath(arcCenter: center, radius: radius + width / 2 + 4, startAngle: 0, endAngle: 2 * .pi, clockwise: true)
        UIColor.black.withAlphaComponent(0.45).setFill()
        backdrop.fill()

        // Turn the map so the sector the phone is in sits at the bottom of the ring.
        let slice = CGFloat.pi / 4
        let turn = CGFloat.pi / 2 - (CGFloat(current ?? 0) + 0.5) * slice
        let gap: CGFloat = 0.07
        for sector in 0..<8 {
            let start = CGFloat(sector) * slice + turn + gap
            let path = UIBezierPath(arcCenter: center, radius: radius, startAngle: start, endAngle: start + slice - 2 * gap, clockwise: true)
            path.lineWidth = width
            path.lineCapStyle = .round
            let done = seen & (1 << UInt8(sector)) != 0
            (done ? UIColor.systemGreen : UIColor.white.withAlphaComponent(0.3)).setStroke()
            path.stroke()
        }
        if current != nil {
            let dot = CGPoint(x: center.x, y: center.y + radius)
            let marker = UIBezierPath(arcCenter: dot, radius: 4, startAngle: 0, endAngle: 2 * .pi, clockwise: true)
            UIColor.white.setFill()
            marker.fill()
        }
    }
}
